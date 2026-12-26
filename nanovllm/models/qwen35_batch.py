"""一个模型调用处理整轮变长请求；所有层共享batch投影。"""

from dataclasses import dataclass

import torch

from nanovllm.layers.qwen35_batch_attention import full_attention_batch
from nanovllm.layers.qwen35_linear_attention import Qwen35DeltaState


@dataclass(slots=True)
class Qwen35BatchOutput:
    logits: torch.Tensor
    states: tuple


def forward_batch(
    model, input_ids, positions, states, lengths, backend, inputs_embeds=None
):
    from nanovllm.models.qwen35 import Qwen35ModelState

    batch, width = input_ids.shape
    if (
        len(states) != batch
        or len(lengths) != batch
        or any(not 0 < n <= width for n in lengths)
        or backend not in ("reference", "flash")
    ):
        raise ValueError("批量状态或有效长度不符")
    for state, n in zip(states, lengths):
        if state is not None and (
            not isinstance(state, Qwen35ModelState)
            or len(state.layers) != len(model.model.layers)
            or state.num_tokens + n > model.config.max_position_embeddings
        ):
            raise ValueError("批量模型历史状态不符")
    if positions is None:
        positions = torch.stack(
            [
                torch.arange(width, device=input_ids.device)
                + (s.num_tokens if s else 0)
                for s in states
            ]
        )
    if positions.shape not in ((batch, width), (3, batch, width)):
        raise ValueError("批量位置形状不符")
    hidden = (
        model.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    )
    sizes = torch.tensor(lengths, device=hidden.device, dtype=torch.long)
    collected = [[] for _ in states]
    for index, layer in enumerate(model.model.layers):
        normalized = layer.input_layernorm(hidden)
        previous = [s.layers[index] if s else None for s in states]
        if layer.layer_type == "linear_attention":
            attention = layer.linear_attn
            conv = hidden.new_zeros(
                batch, attention.conv_dim, attention.conv1d.kernel_size[0]
            )
            recurrent = torch.zeros(
                batch,
                attention.num_v_heads,
                attention.head_k_dim,
                attention.head_v_dim,
                device=hidden.device,
                dtype=torch.float32,
            )
            for i, state in enumerate(previous):
                if state is not None:
                    conv[i] = state.conv[0]
                    recurrent[i] = state.recurrent[0]
            mixed, new = attention(
                normalized, Qwen35DeltaState(conv, recurrent), lengths=sizes
            )
            next_states = [
                Qwen35DeltaState(new.conv[i : i + 1], new.recurrent[i : i + 1])
                for i in range(batch)
            ]
        else:
            mixed, next_states = full_attention_batch(
                layer.self_attn, normalized, positions, previous, lengths, backend
            )
        hidden = hidden + mixed
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        for items, state in zip(collected, next_states):
            items.append(state)
    hidden = model.model.norm(hidden)
    last = hidden[torch.arange(batch, device=hidden.device), sizes - 1]
    output_states = tuple(
        Qwen35ModelState(tuple(items), (old.num_tokens if old else 0) + n)
        for items, old, n in zip(collected, states, lengths)
    )
    return Qwen35BatchOutput(model.lm_head(last), output_states)
