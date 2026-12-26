"""Gated DeltaNet 的因果深度卷积，支持单 token 和多 token 状态续接。"""

import torch
from torch import nn
import torch.nn.functional as F


class Qwen35CausalConv1d(nn.Conv1d):
    """输入/输出 [B,T,C]，状态 [B,C,K]，每个通道独立卷积后做 SiLU。

    状态保留最近 K 个卷积前的输入；边界左侧不足的位置补零。
    参数名称保持 weight / bias，方便未来使用 conv1d.weight 检查点路径。
    """

    def __init__(self, channels: int, kernel_size: int = 4, bias: bool = False,
                 device=None, dtype=None):
        if channels <= 0 or kernel_size <= 0:
            raise ValueError("channels 和 kernel_size 必须为正数")
        super().__init__(channels, channels, kernel_size, groups=channels,
                         padding=kernel_size - 1, bias=bias, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.size(-1) != self.in_channels or x.size(1) == 0:
            raise ValueError("输入必须为非空的 [B,T,channels]")
        batch, length, _ = x.shape
        width = self.kernel_size[0]
        channels_first = x.transpose(1, 2)
        if lengths is not None:
            if state is None:
                state = x.new_zeros(batch, self.in_channels, width)
            if lengths.shape != (batch,) or state.shape != (batch, self.in_channels, width):
                raise ValueError("批量卷积的有效长度或历史状态形状不符")
            combined = torch.cat((state, channels_first), -1)
            indices = lengths[:, None, None] + torch.arange(width, device=x.device)[None, None]
            new_state = combined.gather(2, indices.expand(batch, self.in_channels, width)).clone()
            convolved = F.conv1d(combined, self.weight, self.bias, groups=self.in_channels)[:, :, -length:]
            return F.silu(convolved).to(x.dtype).transpose(1, 2), new_state
        if state is None:
            # 与官方首次 prefill 路径保持一致：两侧padding后，仅取前T项。
            convolved = super().forward(channels_first)[:, :, :length]
            # 正padding补零，负padding裁掉旧输入，统一得到最近K项。
            new_state = F.pad(channels_first, (width - length, 0))
        else:
            if state.shape != (batch, self.in_channels, width):
                raise ValueError("卷积状态应为 [B,channels,kernel_size]")
            if state.device != x.device or state.dtype != x.dtype:
                raise ValueError("卷积状态的设备和精度必须与输入一致")
            combined = torch.cat((state, channels_first), dim=-1).to(self.weight.dtype)
            # 保留K项与官方状态布局一致；clone防止状态持有整段输入的存储。
            new_state = combined[:, :, -width:].clone()
            # combined有K+T项，valid卷积输出T+1项；第一项只覆盖旧状态，应丢弃。
            convolved = F.conv1d(combined, self.weight, self.bias, groups=self.in_channels)[:, :, -length:]
        output = F.silu(convolved).to(x.dtype)
        return output.transpose(1, 2), new_state
