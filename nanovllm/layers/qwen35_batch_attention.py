"""变长请求共享投影和Attention调用；补齐token不进入有效KV。"""

import torch
import torch.nn.functional as F

from nanovllm.layers.qwen35_flash_attention import merge_attention
from nanovllm.layers.qwen35_paged_kv import Qwen35KVDelta, Qwen35PagedKV


def flash_batch_attention(q, k, v, past, lengths, scale):
    from flash_attn import flash_attn_with_kvcache

    if q.device.type != "cuda" or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Flash batch需要CUDA FP16/BF16")
    width = q.shape[1]
    # FA的矩形因果遮罩右下对齐；把有效query放到右侧以匹配各自的KV长度。
    aligned = torch.stack(
        [F.pad(q[i, :n], (0, 0, 0, 0, width - n, 0)) for i, n in enumerate(lengths)]
    )
    sizes = torch.tensor(lengths, device=q.device, dtype=torch.int32)
    current, lse = flash_attn_with_kvcache(
        aligned.contiguous(),
        k.contiguous(),
        v.contiguous(),
        cache_seqlens=sizes,
        causal=True,
        softmax_scale=scale,
        return_softmax_lse=True,
    )
    handles = [p for p in past if p is not None]
    if handles:
        pool, layer_index = handles[0].pool, handles[0].layer_index
        for handle in handles:
            pool.validate_handle(handle)
            if (
                handle.pool is not pool
                or handle.layer_index != layer_index
                or pool.block_size % 256
            ):
                raise ValueError("同一Attention batch需要同一个分页池和层")
        max_blocks = max(len(h.block_table) for h in handles)
        table = torch.tensor(
            [
                list(p.block_table) + [0] * (max_blocks - len(p.block_table))
                if p
                else [0] * max_blocks
                for p in past
            ],
            device=q.device,
            dtype=torch.int32,
        )
        history_sizes = torch.tensor(
            [p.num_tokens if p else 0 for p in past], device=q.device, dtype=torch.int32
        )
        history, history_lse = flash_attn_with_kvcache(
            aligned.contiguous(),
            pool.storage[0, layer_index],
            pool.storage[1, layer_index],
            cache_seqlens=history_sizes,
            block_table=table,
            causal=False,
            softmax_scale=scale,
            return_softmax_lse=True,
        )
        # FA2空cache行的LSE可能返回+inf；该行没有历史贡献，必须显式排除。
        nonempty = history_sizes > 0
        history_lse = history_lse.masked_fill(~nonempty[:, None, None], float("-inf"))
        history = history.masked_fill(~nonempty[:, None, None, None], 0.0)
        current = merge_attention(history, history_lse, current, lse)
    # 左补齐query的结果恢复成右补齐布局。
    return torch.stack(
        [
            F.pad(current[i, width - n :], (0, 0, 0, 0, 0, width - n))
            for i, n in enumerate(lengths)
        ]
    )


def full_attention_batch(layer, x, positions, past, lengths, backend):
    batch, width, _ = x.shape
    projected_q, projected_k, projected_v = layer.project_qkv(x)
    q_gate = projected_q.view(batch, width, layer.num_heads, 2 * layer.head_dim)
    q, gate = q_gate.chunk(2, -1)
    q = layer.q_norm(q)
    k = layer.k_norm(projected_k.view(batch, width, layer.num_kv_heads, layer.head_dim))
    v = projected_v.view(batch, width, layer.num_kv_heads, layer.head_dim)
    q, k = layer.rotary_emb(positions, q, k)
    if backend == "flash":
        if any(p is not None and not isinstance(p, Qwen35PagedKV) for p in past):
            raise ValueError("Flash batch需要分页历史")
        output = flash_batch_attention(q, k, v, past, lengths, layer.scale)
        states = [
            Qwen35KVDelta(
                p, k[i : i + 1, :n].transpose(1, 2), v[i : i + 1, :n].transpose(1, 2)
            )
            for i, (p, n) in enumerate(zip(past, lengths))
        ]
    else:
        states, offsets = [], []
        for i, (p, n) in enumerate(zip(past, lengths)):
            if isinstance(p, Qwen35PagedKV):
                p = p.read()
            current = (
                k[i : i + 1, :n].transpose(1, 2),
                v[i : i + 1, :n].transpose(1, 2),
            )
            offsets.append(0 if p is None else p[0].shape[2])
            states.append(
                current
                if p is None
                else tuple(torch.cat((a, b), 2) for a, b in zip(p, current))
            )
        total = max(s[0].shape[2] for s in states)
        keys, values = [
            torch.cat([F.pad(s[j], (0, 0, 0, total - s[j].shape[2])) for s in states])
            for j in (0, 1)
        ]
        keys, values = (
            t.repeat_interleave(layer.num_groups, 1) for t in (keys, values)
        )
        query = q.transpose(1, 2)
        scores = (query @ keys.transpose(-1, -2)) * layer.scale
        valid = torch.tensor([s[0].shape[2] for s in states], device=x.device)
        offsets = torch.tensor(offsets, device=x.device)
        key_index = torch.arange(total, device=x.device)[None, None, :]
        query_index = (
            offsets[:, None, None] + torch.arange(width, device=x.device)[None, :, None]
        )
        mask = (key_index >= valid[:, None, None]) | (key_index > query_index)
        scores = scores.masked_fill(mask[:, None], torch.finfo(scores.dtype).min)
        output = (
            scores.softmax(-1, dtype=torch.float32).to(q.dtype) @ values
        ).transpose(1, 2)
    output = output.reshape(batch, width, -1) * gate.reshape(batch, width, -1).sigmoid()
    return layer.o_proj(output), states
