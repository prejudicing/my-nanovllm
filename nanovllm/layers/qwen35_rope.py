"""Qwen3.5 default RoPE与三轴interleaved MRoPE，不预分配最大长度表。"""

import torch
from torch import nn


class Qwen35TextRotaryEmbedding(nn.Module):
    """支持展平 [T,H,D] 或批量 [B,T,H,D] 的 Q/K，头数可以不同。"""

    def __init__(
        self,
        head_dim: int,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 10000000.0,
        rope_type: str = "default",
        device: torch.device | str | None = None,
        mrope_section=None,
        mrope_interleaved=True,
    ):
        super().__init__()
        if rope_type != "default":
            raise ValueError("当前仅实现 default RoPE，尚不支持位置缩放变体")
        if head_dim <= 0 or not 0 < partial_rotary_factor <= 1 or rope_theta <= 0:
            raise ValueError("需要正的 head_dim/rope_theta，且 partial_rotary_factor 位于 (0,1]")
        self.head_dim = head_dim
        self.mrope_section = mrope_section
        self.mrope_interleaved = mrope_interleaved
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        if self.rotary_dim == 0 or self.rotary_dim % 2:
            raise ValueError("参与旋转的维度必须是正偶数")
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.int64, device=device).float() / self.rotary_dim)
        )
        # 频率保持 FP32；迁移模块时只迁移设备，不将频率转换为 BF16。
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @classmethod
    def from_config(cls, text_config, device=None):
        rope = text_config.rope_parameters
        return cls(
            head_dim=text_config.head_dim,
            partial_rotary_factor=rope.get("partial_rotary_factor", 1.0),
            rope_theta=rope["rope_theta"],
            rope_type=rope.get("rope_type", "default"),
            device=device,
            mrope_section=rope.get("mrope_section"),
            mrope_interleaved=rope.get("mrope_interleaved", True),
        )

    @torch.no_grad()
    def cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        if positions.ndim not in (1, 2, 3):
            raise ValueError("positions应为[T]、[B,T]或[3,B,T]")
        if self.inv_freq.dtype != torch.float32:
            raise ValueError("inv_freq 必须保留 FP32；请仅迁移 RoPE 的设备，不转换其 buffer 精度")
        # 纯文本的时间/高度/宽度位置相同，interleaved MRoPE 的选择结果退化为一份频率。
        freqs = positions.float().unsqueeze(-1) * self.inv_freq.float()
        if positions.ndim == 3:
            if (positions.shape[0] != 3 or self.mrope_section is None
                    or len(self.mrope_section) != 3 or not self.mrope_interleaved):
                raise ValueError("三轴位置需要配置interleaved MRoPE及三个section")
            combined = freqs[0].clone()
            for axis in (1, 2):
                section = slice(axis, self.mrope_section[axis] * 3, 3)
                combined[..., section] = freqs[axis, ..., section]
            freqs = combined
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(dtype), angles.sin().to(dtype)

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        rotated, untouched = x[..., :self.rotary_dim], x[..., self.rotary_dim:]
        first, second = rotated.chunk(2, dim=-1)
        half_rotated = torch.cat((-second, first), dim=-1)
        # 保留参考实现的输入精度运算顺序；后面的非旋转维度原样保留。
        result = rotated * cos + half_rotated * sin
        return torch.cat((result, untouched), dim=-1)

    def forward(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor):
        if query.ndim not in (3, 4) or key.ndim != query.ndim:
            raise ValueError("Q/K 必须同为 [T,H,D] 或 [B,T,H,D]")
        if query.shape[-1] != self.head_dim or key.shape[-1] != self.head_dim:
            raise ValueError("Q/K 的头维度与 RoPE 配置不符")
        expected_positions = query.shape[:-2]
        valid_positions = positions.shape == expected_positions or positions.shape == (3, *expected_positions)
        if query.shape[:-2] != key.shape[:-2] or not valid_positions:
            raise ValueError("positions 必须与 Q/K 的 token 维度一一对应")
        if query.ndim == 3 and positions.shape == (3, query.shape[0]):
            cos, sin = self.cos_sin(positions[:, None], query.dtype)
            cos, sin = cos.squeeze(0), sin.squeeze(0)
        else:
            cos, sin = self.cos_sin(positions, query.dtype)
        # 在头维度广播，同一 token 的所有 Q/K 头使用相同位置。
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return self._rotate(query, cos, sin), self._rotate(key, cos, sin)
