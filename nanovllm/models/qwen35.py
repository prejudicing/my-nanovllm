"""Qwen3.5文本骨干：支持外部图像embedding、批量前向及TP转换。"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open

from nanovllm.layers.qwen35_attention import Qwen35FullAttention
from nanovllm.layers.qwen35_linear_attention import (
    Qwen35DeltaState,
    Qwen35GatedDeltaNet,
)
from nanovllm.layers.qwen35_norm import Qwen35RMSNorm
from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKV, Qwen35KVDelta


LayerState = (
    Qwen35DeltaState | tuple[torch.Tensor, torch.Tensor] | Qwen35PagedKV | Qwen35KVDelta
)


@dataclass(slots=True)
class Qwen35ModelState:
    layers: tuple[LayerState, ...]
    num_tokens: int

    @property
    def kv_length(self):
        for item in self.layers:
            if isinstance(item, (Qwen35PagedKV, Qwen35KVDelta)):
                return item.num_tokens
            if isinstance(item, tuple):
                return item[0].shape[2]
        return 0


@dataclass(slots=True)
class Qwen35Output:
    logits: torch.Tensor
    state: Qwen35ModelState | None
    hidden_states: tuple[torch.Tensor, ...] | None


class Qwen35MLP(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError("当前MLP只支持SiLU")
        options = dict(bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, **options
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, **options
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, **options
        )

    def forward(self, x):
        if hasattr(self, "gate_up_proj"):
            gate, up = self.gate_up_proj(x).chunk(2, -1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen35DecoderLayer(nn.Module):
    def __init__(self, config, layer_id, device=None, dtype=None):
        super().__init__()
        self.layer_type = config.layer_types[layer_id]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen35GatedDeltaNet(config, device=device, dtype=dtype)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen35FullAttention(config, device=device, dtype=dtype)
        else:
            raise ValueError(f"不支持的层类型：{self.layer_type}")
        self.input_layernorm = Qwen35RMSNorm(
            config.hidden_size, config.rms_norm_eps
        ).to(device=device, dtype=dtype)
        self.post_attention_layernorm = Qwen35RMSNorm(
            config.hidden_size, config.rms_norm_eps
        ).to(device=device, dtype=dtype)
        self.mlp = Qwen35MLP(config, device=device, dtype=dtype)

    def forward(
        self, x, positions, state=None, use_cache=True, attention_backend="reference"
    ):
        normalized = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            if state is not None and not isinstance(state, Qwen35DeltaState):
                raise ValueError("linear_attention需要双状态对象")
            mixed, new_state = self.linear_attn(normalized, state, use_cache=use_cache)
        else:
            if state is not None and not isinstance(state, (tuple, Qwen35PagedKV)):
                raise ValueError("full_attention需要(K,V)或分页KV句柄")
            mixed, new_state = self.self_attn(
                normalized,
                positions,
                state,
                use_cache=use_cache,
                attention_backend=attention_backend,
            )
        x = x + mixed
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_state


class Qwen35TextModel(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        if len(config.layer_types) != config.num_hidden_layers:
            raise ValueError("layer_types必须与层数一致")
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, device=device, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                Qwen35DecoderLayer(config, i, device=device, dtype=dtype)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen35RMSNorm(config.hidden_size, config.rms_norm_eps).to(
            device=device, dtype=dtype
        )

    def forward(
        self,
        input_ids,
        positions,
        state=None,
        use_cache=True,
        output_hidden_states=False,
        attention_backend="reference",
        inputs_embeds=None,
    ):
        hidden = (
            self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        collected, new_states = [], []
        for i, layer in enumerate(self.layers):
            # 与固定版本Transformers一致：记录每层输入，末项记录最终Norm输出。
            if output_hidden_states:
                collected.append(hidden)
            hidden, next_state = layer(
                hidden,
                positions,
                None if state is None else state.layers[i],
                use_cache,
                attention_backend=attention_backend,
            )
            if use_cache:
                new_states.append(next_state)
        hidden = self.norm(hidden)
        if output_hidden_states:
            collected.append(hidden)
        offset = 0 if state is None else state.num_tokens
        new_state = (
            Qwen35ModelState(tuple(new_states), offset + input_ids.size(1))
            if use_cache
            else None
        )
        return hidden, new_state, tuple(collected) if output_hidden_states else None


class Qwen35ForCausalLM(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.config = config
        self.model = Qwen35TextModel(config, device=device, dtype=dtype)
        # 共享词表权重时不另外申请一个完整GPU输出矩阵。
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            device="meta" if config.tie_word_embeddings else device,
            dtype=dtype,
        )
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids,
        positions=None,
        state=None,
        use_cache=True,
        output_hidden_states=False,
        attention_backend="reference",
        inputs_embeds=None,
        batch_lengths=None,
    ):
        if batch_lengths is not None:
            if not use_cache or output_hidden_states:
                raise ValueError(
                    "批量执行路径需要use_cache=True，暂不收集逐层hidden_states"
                )
            if input_ids.ndim == 1:
                from nanovllm.models.qwen35_packed import forward_packed

                return forward_packed(
                    self,
                    input_ids,
                    positions,
                    state,
                    batch_lengths,
                    attention_backend,
                    inputs_embeds,
                )
            from nanovllm.models.qwen35_batch import forward_batch

            return forward_batch(
                self,
                input_ids,
                positions,
                state,
                batch_lengths,
                attention_backend,
                inputs_embeds,
            )
        if attention_backend not in ("reference", "flash"):
            raise ValueError("未知Attention后端")
        if input_ids.ndim != 2 or input_ids.size(0) == 0 or input_ids.size(1) == 0:
            raise ValueError("input_ids应为非空、无padding的[B,T]")
        offset = 0
        if state is not None:
            if not isinstance(state, Qwen35ModelState) or len(state.layers) != len(
                self.model.layers
            ):
                raise ValueError("模型状态类型或层数不符")
            if state.num_tokens < 0 or any(item is None for item in state.layers):
                raise ValueError("不能使用缺失层状态或负长度状态")
            offset = state.num_tokens
            for layer, item in zip(self.model.layers, state.layers):
                if layer.layer_type == "full_attention" and isinstance(
                    item, Qwen35PagedKV
                ):
                    if input_ids.size(0) != 1 or item.num_tokens != offset:
                        raise ValueError("分页KV仅支持单请求且长度必须与模型状态一致")
                    continue
                if layer.layer_type == "full_attention" and (
                    not isinstance(item, tuple)
                    or len(item) != 2
                    or item[0].ndim != 4
                    or item[0].size(2) != offset
                ):
                    raise ValueError("Full Attention缓存长度与模型状态进度不一致")
        if offset + input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("输入与历史总长度超过模型位置上限")
        if positions is None:
            positions = torch.arange(
                offset, offset + input_ids.size(1), device=input_ids.device
            )
            positions = positions.unsqueeze(0).expand(input_ids.size(0), -1)
        if positions.shape not in (input_ids.shape, (3, *input_ids.shape)):
            raise ValueError("positions应为[B,T]或[3,B,T]")
        if inputs_embeds is not None and (
            inputs_embeds.shape != (*input_ids.shape, self.config.hidden_size)
            or inputs_embeds.device != self.model.embed_tokens.weight.device
            or inputs_embeds.dtype != self.model.embed_tokens.weight.dtype
        ):
            raise ValueError("inputs_embeds的形状、精度或设备不符")
        hidden, next_state, collected = self.model(
            input_ids,
            positions,
            state,
            use_cache,
            output_hidden_states,
            attention_backend=attention_backend,
            inputs_embeds=inputs_embeds,
        )
        return Qwen35Output(self.lm_head(hidden), next_state, collected)

    @torch.no_grad()
    def load_weights(self, path: str | Path) -> dict:
        """按名称严格加载未量化检查点，明确忽略视觉/MTP参数，保留目标参数dtype。"""
        files = sorted(Path(path).glob("*.safetensors"))
        if not files:
            raise ValueError("模型目录中没有Safetensors权重")
        parameters = dict(self.named_parameters())
        loaded, skipped = set(), {"vision": 0, "mtp": 0}
        prefix = "model.language_model."
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as weights:
                for source_name in weights.keys():
                    if source_name.startswith("model.visual."):
                        skipped["vision"] += 1
                        continue
                    if source_name.startswith("mtp."):
                        skipped["mtp"] += 1
                        continue
                    name = (
                        "model." + source_name[len(prefix) :]
                        if source_name.startswith(prefix)
                        else source_name
                    )
                    # 某些共享检查点也保存lm_head；把它归并到同一个参数并检查内容。
                    if name == "lm_head.weight" and self.config.tie_word_embeddings:
                        name = "model.embed_tokens.weight"
                    from nanovllm.layers.qwen35_packed_linear import (
                        expand_packed_weight,
                    )

                    tensor = weights.get_tensor(source_name)
                    for name, tensor in expand_packed_weight(name, tensor, parameters):
                        if name not in parameters:
                            raise ValueError(f"未知文本权重：{source_name}")
                        target = parameters[name]
                        if tensor.shape != target.shape:
                            raise ValueError(
                                f"权重形状不符：{source_name} {tensor.shape} != {target.shape}"
                            )
                        if tensor.dtype not in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                            torch.float64,
                        ):
                            raise ValueError(f"当前不支持量化权重：{source_name}")
                        if name in loaded:
                            if not (
                                self.config.tie_word_embeddings
                                and name == "model.embed_tokens.weight"
                                and torch.equal(
                                    target,
                                    tensor.to(device=target.device, dtype=target.dtype),
                                )
                            ):
                                raise ValueError(f"重复或不一致的权重：{source_name}")
                            continue
                        target.copy_(tensor)
                        loaded.add(name)
        missing = parameters.keys() - loaded
        if missing:
            raise ValueError(f"缺少文本权重：{sorted(missing)}")
        return {"loaded": len(loaded), "skipped": skipped}
