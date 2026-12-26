"""在加载/TP切分之后物理合并投影，前向不重复拼接权重。"""

import torch
from torch import nn


def merge_linears(linears):
    first = linears[0]
    if any(
        l.in_features != first.in_features or (l.bias is None) != (first.bias is None)
        for l in linears
    ):
        raise ValueError("只能合并输入维度和bias配置一致的投影")
    merged = nn.Linear(
        first.in_features,
        sum(l.out_features for l in linears),
        bias=first.bias is not None,
        device="meta",
        dtype=first.weight.dtype,
    )
    merged.weight = nn.Parameter(torch.cat([l.weight.detach() for l in linears], 0))
    if first.bias is not None:
        merged.bias = nn.Parameter(torch.cat([l.bias.detach() for l in linears], 0))
    return merged


def fuse_projections(model):
    for layer in model.model.layers:
        if layer.layer_type == "full_attention":
            a = layer.self_attn
            if not hasattr(a, "qkv_proj"):
                a.qkv_sizes = (
                    a.q_proj.out_features,
                    a.k_proj.out_features,
                    a.v_proj.out_features,
                )
                a.qkv_proj = merge_linears([a.q_proj, a.k_proj, a.v_proj])
                del a.q_proj, a.k_proj, a.v_proj
        else:
            a = layer.linear_attn
            if not hasattr(a, "in_proj_zab"):
                a.zab_sizes = (
                    a.in_proj_z.out_features,
                    a.in_proj_a.out_features,
                    a.in_proj_b.out_features,
                )
                a.in_proj_zab = merge_linears([a.in_proj_z, a.in_proj_a, a.in_proj_b])
                del a.in_proj_z, a.in_proj_a, a.in_proj_b
        m = layer.mlp
        if not hasattr(m, "gate_up_proj"):
            m.gate_up_proj = merge_linears([m.gate_proj, m.up_proj])
            del m.gate_proj, m.up_proj
    model.fused_projections = True
    return model


def expand_packed_weight(name, tensor, parameters):
    """允许物理合并后的本地state_dict重新加载进原始HF命名的模型。"""
    for packed, parts in (
        ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
        ("gate_up_proj", ("gate_proj", "up_proj")),
        ("in_proj_zab", ("in_proj_z", "in_proj_a", "in_proj_b")),
    ):
        for suffix in ("weight", "bias"):
            ending = f"{packed}.{suffix}"
            if name.endswith(ending):
                prefix = name[: -len(ending)]
                names = [prefix + p + "." + suffix for p in parts]
                if not all(n in parameters for n in names):
                    break
                sizes = [parameters[n].shape[0] for n in names]
                if tensor.ndim == 0 or tensor.shape[0] != sum(sizes):
                    raise ValueError(f"合并权重形状不符：{name}")
                return list(zip(names, tensor.split(sizes, 0)))
    return [(name, tensor)]
