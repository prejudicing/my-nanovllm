import torch
from torch import nn
import torch.nn.functional as F


# SwiGLU 门控激活：输入前半为 gate，后半为 up，输出 SiLU(gate) * up。
class SiluAndMul(nn.Module):

    # 将激活和逐元素乘法交给编译器优化，减少中间张量和算子发射开销。
    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
