"""词表并行：embedding求和还原hidden，LM Head仅rank 0汇集完整logits。"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


def vocab_slice(weight, rank, size):
    width = (weight.shape[0] + size - 1) // size
    start = rank * width
    part = weight[start : min(start + width, weight.shape[0])].detach().clone()
    return nn.Parameter(F.pad(part, (0, 0, 0, width - part.shape[0]))), start, width


class Qwen35VocabEmbedding(nn.Module):
    def __init__(self, embedding, rank, size, group=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = embedding.weight.shape
        self.weight, self.start, self.local_size = vocab_slice(
            embedding.weight, rank, size
        )
        self.end = min(self.start + self.local_size, self.num_embeddings)
        self.group = group

    def forward(self, ids):
        valid = (ids >= self.start) & (ids < self.end)
        local = (ids - self.start).masked_fill(~valid, 0)
        output = F.embedding(local, self.weight).masked_fill(~valid.unsqueeze(-1), 0.0)
        dist.all_reduce(output, group=self.group)
        return output


class Qwen35VocabHead(nn.Module):
    def __init__(self, head, rank, size, group=None, shared_weight=None):
        super().__init__()
        self.vocab_size, self.in_features = head.weight.shape
        if shared_weight is None:
            self.weight, self.start, self.local_size = vocab_slice(
                head.weight, rank, size
            )
        else:
            self.weight = shared_weight
            self.local_size = shared_weight.shape[0]
            self.start = rank * self.local_size
        self.rank, self.size, self.group = rank, size, group

    def forward(self, x):
        logits = F.linear(x, self.weight)
        valid = self.vocab_size - self.start
        if valid < self.local_size:
            logits[..., max(valid, 0) :] = float("-inf")
        gathered = (
            [torch.empty_like(logits) for _ in range(self.size)]
            if self.rank == 0
            else None
        )
        dist.gather(logits, gather_list=gathered, dst=0, group=self.group)
        # worker只保留本地logits，执行器不会在非0 rank采样。
        return (
            torch.cat(gathered, -1)[..., : self.vocab_size]
            if self.rank == 0
            else logits
        )
