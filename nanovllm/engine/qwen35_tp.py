"""Qwen3.5推理张量并行：按头/MLP中间维度切分，行投影all_reduce。"""

from copy import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.qwen35_conv import Qwen35CausalConv1d
from nanovllm.layers.qwen35_vocab import Qwen35VocabEmbedding, Qwen35VocabHead


class Qwen35TPRowLinear(nn.Module):
    def __init__(self, linear, rank, size, group=None):
        super().__init__()
        self.in_features = linear.in_features // size
        self.out_features = linear.out_features
        self.weight = nn.Parameter(
            linear.weight[:, rank * self.in_features : (rank + 1) * self.in_features]
            .detach()
            .clone()
        )
        self.bias = (
            nn.Parameter(linear.bias.detach().clone())
            if linear.bias is not None
            else None
        )
        self.rank, self.group = rank, group

    def forward(self, x):
        output = F.linear(x, self.weight, self.bias if self.rank == 0 else None)
        dist.all_reduce(output, group=self.group)
        return output


def column(linear, indices):
    result = nn.Linear(
        linear.in_features,
        len(indices),
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    result.weight = nn.Parameter(linear.weight[indices].detach().clone())
    if linear.bias is not None:
        result.bias = nn.Parameter(linear.bias[indices].detach().clone())
    return result


def validate_tp(config, size):
    if not isinstance(size, int) or size < 1:
        raise ValueError("tensor_parallel_size需要为正整数")
    for key in (
        "num_attention_heads",
        "num_key_value_heads",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "intermediate_size",
    ):
        if getattr(config, key) % size:
            raise ValueError(f"{key}必须可被TP数量{size}整除；当前尚未复制KV头")


def shard_model(model, rank, size, group=None):
    validate_tp(model.config, size)
    if not 0 <= rank < size or hasattr(model, "tp_size"):
        raise ValueError("非法TP rank或重复切分模型")
    if size == 1:
        return model
    if getattr(model, "fused_projections", False):
        raise ValueError("请先加载和TP切分，再合并投影")
    embedding = Qwen35VocabEmbedding(model.model.embed_tokens, rank, size, group)
    head = Qwen35VocabHead(
        model.lm_head,
        rank,
        size,
        group,
        shared_weight=embedding.weight if model.config.tie_word_embeddings else None,
    )
    model.model.embed_tokens, model.lm_head = embedding, head
    for layer in model.model.layers:
        if layer.layer_type == "full_attention":
            a = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj"):
                linear = getattr(a, name)
                n = linear.out_features // size
                setattr(
                    a,
                    name,
                    column(
                        linear,
                        slice_indices(rank * n, (rank + 1) * n, linear.weight.device),
                    ),
                )
            a.o_proj = Qwen35TPRowLinear(a.o_proj, rank, size, group)
            a.num_heads //= size
            a.num_kv_heads //= size
        else:
            a = layer.linear_attn
            k, v = a.key_dim, a.value_dim
            local_k, local_v = k // size, v // size
            indices = torch.cat(
                [
                    slice_indices(rank * local_k, (rank + 1) * local_k, a.A_log.device),
                    slice_indices(
                        k + rank * local_k, k + (rank + 1) * local_k, a.A_log.device
                    ),
                    slice_indices(
                        2 * k + rank * local_v,
                        2 * k + (rank + 1) * local_v,
                        a.A_log.device,
                    ),
                ]
            )
            a.in_proj_qkv = column(a.in_proj_qkv, indices)
            for name in ("in_proj_z", "in_proj_a", "in_proj_b"):
                linear = getattr(a, name)
                n = linear.out_features // size
                setattr(
                    a,
                    name,
                    column(
                        linear,
                        slice_indices(rank * n, (rank + 1) * n, linear.weight.device),
                    ),
                )
            conv = Qwen35CausalConv1d(
                len(indices),
                a.conv1d.kernel_size[0],
                bias=a.conv1d.bias is not None,
                device=a.conv1d.weight.device,
                dtype=a.conv1d.weight.dtype,
            )
            conv.weight = nn.Parameter(a.conv1d.weight[indices].detach().clone())
            if conv.bias is not None:
                conv.bias = nn.Parameter(a.conv1d.bias[indices].detach().clone())
            a.conv1d = conv
            heads = a.num_v_heads // size
            a.A_log = nn.Parameter(
                a.A_log[rank * heads : (rank + 1) * heads].detach().clone()
            )
            a.dt_bias = nn.Parameter(
                a.dt_bias[rank * heads : (rank + 1) * heads].detach().clone()
            )
            a.out_proj = Qwen35TPRowLinear(a.out_proj, rank, size, group)
            a.num_k_heads //= size
            a.num_v_heads //= size
            a.key_dim, a.value_dim = local_k, local_v
            a.conv_dim = 2 * local_k + local_v
        for name in ("gate_proj", "up_proj"):
            linear = getattr(layer.mlp, name)
            n = linear.out_features // size
            setattr(
                layer.mlp,
                name,
                column(
                    linear,
                    slice_indices(rank * n, (rank + 1) * n, linear.weight.device),
                ),
            )
        layer.mlp.down_proj = Qwen35TPRowLinear(layer.mlp.down_proj, rank, size, group)
    model.cache_config = copy(model.config)
    for key in (
        "num_attention_heads",
        "num_key_value_heads",
        "linear_num_key_heads",
        "linear_num_value_heads",
    ):
        setattr(model.cache_config, key, getattr(model.config, key) // size)
    model.tp_size, model.tp_rank = size, rank
    return model


def slice_indices(start, end, device):
    return torch.arange(start, end, device=device)
