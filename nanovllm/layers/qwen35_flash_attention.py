"""分页历史与当前段分别计算Attention，用LSE合并；不提前写缓存。"""

import torch

from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKV


def merge_attention(old_output, old_lse, new_output, new_lse):
    """输出[B,T,H,D]，LSE[B,H,T]；合并两个互不重叠的key集合。"""
    total = torch.logaddexp(old_lse.float(), new_lse.float())
    old_weight = (old_lse.float() - total).exp().transpose(1, 2).unsqueeze(-1)
    new_weight = (new_lse.float() - total).exp().transpose(1, 2).unsqueeze(-1)
    # 变长batch的无效query可能在两段都被遮罩，LSE均为-inf。
    old_weight = torch.nan_to_num(old_weight, nan=0.)
    new_weight = torch.nan_to_num(new_weight, nan=0.)
    return (old_output.float() * old_weight + new_output.float() * new_weight).to(new_output.dtype)


def flash_paged_attention(query, key, value, past: Qwen35PagedKV | None, scale):
    """Q/K/V为[B,T,H,D]。当前只支持单请求CUDA半精度推理。"""
    if (query.device.type != "cuda" or query.dtype not in (torch.float16, torch.bfloat16)
            or query.ndim != 4 or query.shape[0] != 1 or query.shape[1] == 0 or query.shape[2] == 0
            or not 0 < query.shape[-1] <= 256
            or query.shape[-1] % 8):
        raise ValueError("Flash分页路径需要单请求CUDA FP16/BF16，head_dim为8的倍数且不超过256")
    if (key.ndim != 4 or value.shape != key.shape or key.shape[:2] != query.shape[:2]
            or key.shape[-1] != query.shape[-1] or key.shape[2] <= 0
            or query.shape[2] % key.shape[2]
            or key.dtype != query.dtype or value.dtype != query.dtype
            or key.device != query.device or value.device != query.device):
        raise ValueError("Flash Attention的Q/K/V形状、精度或设备不一致")
    if past is not None:
        if not isinstance(past, Qwen35PagedKV):
            raise ValueError("Flash路径的历史必须为分页KV句柄")
        past.pool.validate_handle(past)
        storage = past.pool.storage
        if (storage.device != query.device or storage.dtype != query.dtype
                or past.pool.block_size % 256 or past.pool.num_kv_heads != key.shape[2]
                or past.pool.head_dim != query.shape[-1]):
            raise ValueError("Flash分页缓存的设备、精度、头维度或块大小不符")
    # 延迟导入，让CPU参考模型保持可用；导入/执行失败直接报告，不静默回退。
    from flash_attn import flash_attn_with_kvcache

    query, key, value = (x.contiguous() for x in (query, key, value))
    lengths = torch.tensor([key.shape[1]], dtype=torch.int32, device=query.device)
    # 不传k/v写入参数：把本轮KV作为只读连续cache，避免诊断用attention概率矩阵。
    current_output, current_lse = flash_attn_with_kvcache(
        query, key, value, cache_seqlens=lengths, softmax_scale=scale,
        causal=True, return_softmax_lse=True,
    )
    if past is None:
        return current_output
    pool = past.pool
    table = torch.tensor([past.block_table], dtype=torch.int32, device=query.device)
    lengths = torch.tensor([past.num_tokens], dtype=torch.int32, device=query.device)
    # 历史token全部位于本轮查询之前，所以历史分支无需再加三角遮罩。
    history_output, history_lse = flash_attn_with_kvcache(
        query, pool.storage[0, past.layer_index], pool.storage[1, past.layer_index],
        cache_seqlens=lengths, block_table=table, softmax_scale=scale,
        causal=False, return_softmax_lse=True,
    )
    return merge_attention(history_output, history_lse, current_output, current_lse)
