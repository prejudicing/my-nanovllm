import torch
from torch import nn


# 按温度调整后的概率分布采样，每个请求返回一个 token ID。
class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # 用 float32 做温度缩放和 softmax，输入形状为 [请求数, 词表大小]。
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        # 指数竞争采样：对概率除以独立 Exp(1) 噪声再取最大值，等价于按概率抽样。
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
