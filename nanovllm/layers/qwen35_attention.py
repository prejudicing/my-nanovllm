"""Qwen3.5 单卡 Full Attention：支持动态KV或分页KV句柄的参考读取。"""

import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.qwen35_norm import Qwen35RMSNorm
from nanovllm.layers.qwen35_rope import Qwen35TextRotaryEmbedding
from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKV, Qwen35KVDelta


class Qwen35FullAttention(nn.Module):
    """输入为等长、无 padding 的 [B,T,hidden_size]；KV 由调用者持有。

    past_key_value 是当前层已经旋转后的 K 和原始 V，均为 [B,KV头数,S,D]。
    也可以是单请求分页KV句柄；参考路径按块表读回历史后继续计算。
    reference返回完整KV；flash返回仅含本轮KV的Qwen35KVDelta，需经池提交后继续。
    use_cache=False时第二项为None。
    """

    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        if self.num_heads <= 0 or self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads:
            raise ValueError("Q 头数必须是正 KV 头数的整数倍")
        if not getattr(config, "attn_output_gate", True):
            raise ValueError("当前实现针对带输出门控的 Qwen3.5 Full Attention")
        if config.attention_dropout != 0:
            raise ValueError("当前参考推理层只支持 attention_dropout=0")
        self.scale = self.head_dim ** -0.5
        self.num_groups = self.num_heads // self.num_kv_heads
        options = dict(bias=config.attention_bias, device=device, dtype=dtype)
        # Q 和 gate 在每个头内部拼接：[Q头0, gate头0, Q头1, gate头1, ...]。
        self.q_proj = nn.Linear(self.hidden_size, 2 * self.num_heads * self.head_dim, **options)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, **options)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, **options)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, **options)
        self.q_norm = Qwen35RMSNorm(self.head_dim, config.rms_norm_eps).to(device=device, dtype=dtype)
        self.k_norm = Qwen35RMSNorm(self.head_dim, config.rms_norm_eps).to(device=device, dtype=dtype)
        # 频率 buffer 保留 FP32；参数精度通过上面的构造参数设置。
        self.rotary_emb = Qwen35TextRotaryEmbedding.from_config(config, device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | Qwen35PagedKV | None = None,
        use_cache: bool = True,
        attention_backend: str = "reference",
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | Qwen35KVDelta | None]:
        if attention_backend not in ("reference", "flash"):
            raise ValueError("未知Attention后端")
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError("hidden_states 必须为 [B,T,hidden_size]")
        batch, length, _ = hidden_states.shape
        if length == 0 or positions.shape not in ((batch, length), (3, batch, length)):
            raise ValueError("需要非空输入，positions应为[B,T]或[3,B,T]")
        projected_q, projected_k, projected_v = self.project_qkv(hidden_states)
        q_gate = projected_q.view(batch, length, self.num_heads, 2 * self.head_dim)
        query, gate = q_gate.chunk(2, dim=-1)
        gate = gate.reshape(batch, length, -1)
        query = self.q_norm(query)
        key = self.k_norm(projected_k.view(batch, length, self.num_kv_heads, self.head_dim))
        value = projected_v.view(batch, length, self.num_kv_heads, self.head_dim)
        query, key = self.rotary_emb(positions, query, key)
        if attention_backend == "flash":
            from nanovllm.layers.qwen35_flash_attention import flash_paged_attention

            attended = flash_paged_attention(query, key, value, past_key_value, self.scale)
            attended = attended.reshape(batch, length, self.num_heads * self.head_dim)
            attended = attended * torch.sigmoid(gate)
            new_state = Qwen35KVDelta(past_key_value, key.transpose(1, 2), value.transpose(1, 2)) if use_cache else None
            return self.o_proj(attended), new_state
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))

        past_length = 0
        if past_key_value is not None:
            if isinstance(past_key_value, Qwen35PagedKV):
                # 参考路径先按块表读回连续历史；后续可替换为直接读取物理块的算子。
                past_key_value = past_key_value.read()
            past_key, past_value = past_key_value
            expected = (batch, self.num_kv_heads)
            if (past_key.ndim != 4 or past_key.shape != past_value.shape
                    or past_key.shape[:2] != expected or past_key.shape[-1] != self.head_dim):
                raise ValueError("历史 KV 形状应为 [B,KV头数,S,head_dim]")
            past_length = past_key.shape[2]
            # 历史 K 已旋转，不再次做 RoPE；生成新张量，不改写调用者的旧缓存。
            key = torch.cat((past_key, key), dim=2)
            value = torch.cat((past_value, value), dim=2)
        new_key_value = (key, value) if use_cache else None

        # 只在计算中展开 GQA 共享关系；缓存本身仍保持 num_kv_heads 个头。
        expanded_key = key.repeat_interleave(self.num_groups, dim=1)
        expanded_value = value.repeat_interleave(self.num_groups, dim=1)
        scores = torch.matmul(query, expanded_key.transpose(-1, -2)) * self.scale
        # 续段的查询从 past_length 开始，不能用左上对齐的普通 T×S 三角遮罩。
        query_indices = past_length + torch.arange(length, device=hidden_states.device)
        key_indices = torch.arange(past_length + length, device=hidden_states.device)
        future = key_indices.unsqueeze(0) > query_indices.unsqueeze(1)
        mask = torch.zeros((length, past_length + length), dtype=query.dtype, device=query.device)
        mask.masked_fill_(future, torch.finfo(query.dtype).min)
        scores = scores + mask
        probabilities = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        attended = torch.matmul(probabilities, expanded_value).transpose(1, 2).contiguous()
        attended = attended.reshape(batch, length, self.num_heads * self.head_dim)
        attended = attended * torch.sigmoid(gate)
        return self.o_proj(attended), new_key_value

    def project_qkv(self, x):
        if hasattr(self, 'qkv_proj'):
            return self.qkv_proj(x).split(self.qkv_sizes, dim=-1)
        return self.q_proj(x), self.k_proj(x), self.v_proj(x)
