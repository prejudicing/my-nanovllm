"""Qwen3.5 归一化的可读实现，先对齐数值，再考虑融合和编译优化。

参考：Transformers v5.3.0 modeling_qwen3_5.py 的两种 RMSNorm。
"""

import torch
from torch import nn
import torch.nn.functional as F


class Qwen35RMSNorm(nn.Module):
    """用于 Decoder、Full Attention Q/K 和模型最终归一化。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # 检查点保存的是相对于 1 的偏移，不能直接作为缩放系数使用。
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(variance + self.eps)
        # 缩放也使用 FP32，最后才恢复输入精度。
        return (normalized * (1.0 + self.weight.float())).to(x.dtype)


class Qwen35RMSNormGated(nn.Module):
    """用于 Gated DeltaNet：先归一化和缩放，再乘 SiLU 门控。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # 与普通 Qwen3.5 RMSNorm 不同，此处使用 weight 本身。
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(variance + self.eps)
        # 保留参考实现的中间舍入顺序，不能简单合并成一个 FP32 公式。
        scaled = self.weight * normalized.to(x.dtype)
        gated = scaled * F.silu(gate.float())
        return gated.to(x.dtype)
