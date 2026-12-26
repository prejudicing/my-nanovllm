"""单卡 Gated DeltaNet 参考层，显式传递卷积和循环两种状态。"""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.qwen35_conv import Qwen35CausalConv1d
from nanovllm.layers.qwen35_delta import gated_delta_rule
from nanovllm.layers.qwen35_norm import Qwen35RMSNormGated


@dataclass(slots=True)
class Qwen35DeltaState:
    conv: torch.Tensor  # [B, 2*key_dim+value_dim, conv_width]，输入精度
    recurrent: torch.Tensor  # [B, value_heads, key_head_dim, value_head_dim]，FP32


class Qwen35GatedDeltaNet(nn.Module):
    """无 padding、等长 batch 的 [B,T,hidden_size]；尚不管理请求状态slot。"""

    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError("当前仅实现 SiLU 激活的 Qwen3.5")
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        if (
            min(self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim)
            <= 0
            or self.num_v_heads % self.num_k_heads
        ):
            raise ValueError("需要正的头数/维度，且V头数是K头数的整数倍")
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        options = dict(bias=False, device=device, dtype=dtype)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, **options)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, **options)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, **options)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, **options)
        self.conv1d = Qwen35CausalConv1d(
            self.conv_dim, config.linear_conv_kernel_dim, device=device, dtype=dtype
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, **options)
        self.dt_bias = nn.Parameter(
            torch.ones(self.num_v_heads, device=device, dtype=dtype)
        )
        # 保留检查点中这两类参数的FP32精度；其余投影可使用BF16。
        self.A_log = nn.Parameter(
            torch.zeros(self.num_v_heads, device=device, dtype=torch.float32)
        )
        self.norm = Qwen35RMSNormGated(self.head_v_dim, config.rms_norm_eps).to(
            device=device, dtype=torch.float32
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        state: Qwen35DeltaState | None = None,
        use_cache: bool = True,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Qwen35DeltaState | None]:
        if (
            hidden_states.ndim != 3
            or hidden_states.size(-1) != self.hidden_size
            or hidden_states.size(1) == 0
        ):
            raise ValueError("输入必须是非空的[B,T,hidden_size]")
        if state is not None and not isinstance(state, Qwen35DeltaState):
            raise ValueError("续接时需要完整的Qwen35DeltaState，不能只传一种状态")
        if state is not None and (
            not isinstance(state.conv, torch.Tensor)
            or not isinstance(state.recurrent, torch.Tensor)
        ):
            raise ValueError("卷积状态和循环状态必须同时存在")
        if self.A_log.dtype != torch.float32 or self.norm.weight.dtype != torch.float32:
            raise ValueError("A_log和门控Norm权重需要保留FP32；请在构造时设置投影dtype")
        batch, length, _ = hidden_states.shape
        mixed = self.in_proj_qkv(hidden_states)
        z, a, b = self.project_aux(hidden_states)
        z = z.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        mixed, conv_state = self.conv1d(
            mixed, None if state is None else state.conv, lengths=lengths
        )
        query, key, value = mixed.split(
            (self.key_dim, self.key_dim, self.value_dim), dim=-1
        )
        query, key = (
            x.reshape(batch, length, self.num_k_heads, self.head_k_dim)
            for x in (query, key)
        )
        value = value.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads != self.num_k_heads:
            groups = self.num_v_heads // self.num_k_heads
            query, key = (x.repeat_interleave(groups, dim=2) for x in (query, key))
        attended, recurrent_state = gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            initial_state=None if state is None else state.recurrent,
            output_final_state=use_cache,
            lengths=lengths,
        )
        # 每个V头独立做门控Norm，所有头共享同一份head_v_dim长度的权重。
        attended = self.norm(
            attended.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)
        )
        output = self.out_proj(attended.reshape(batch, length, self.value_dim))
        new_state = Qwen35DeltaState(conv_state, recurrent_state) if use_cache else None
        return output, new_state

    def project_aux(self, x):
        if hasattr(self, "in_proj_zab"):
            return self.in_proj_zab(x).split(self.zab_sizes, dim=-1)
        return self.in_proj_z(x), self.in_proj_a(x), self.in_proj_b(x)
