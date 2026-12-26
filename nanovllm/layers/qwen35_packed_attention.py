"""拼接token的变长Attention，当前段/分页历史均不补齐query。"""

import torch

from nanovllm.layers.qwen35_paged_kv import Qwen35KVDelta, Qwen35PagedKV


def flash_packed_attention(q, k, v, past, lengths, cu, owner, scale, meta=None):
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    q, k, v = (t.contiguous() for t in (q, k, v))
    count = len(lengths)
    single = max(lengths) == 1
    if single:
        output, lse = flash_attn_with_kvcache(
            q[:, None],
            k[:, None],
            v[:, None],
            cache_seqlens=torch.ones(count, device=q.device, dtype=torch.int32),
            causal=True,
            softmax_scale=scale,
            return_softmax_lse=True,
        )
        output, lse = output[:, 0], lse[:, :, 0].transpose(0, 1)
    else:
        output, lse, diagnostic = flash_attn_varlen_func(
            q,
            k,
            v,
            cu,
            cu,
            max(lengths),
            max(lengths),
            dropout_p=0.0,
            softmax_scale=scale,
            causal=True,
            return_attn_probs=True,
        )
        # 固定FA2版本在dropout=0时不分配诊断概率矩阵，只返回LSE。
        if diagnostic.numel():
            raise RuntimeError("当前FlashAttention版本分配了诊断矩阵，请使用已验证版本")
    handles = [p for p in past if p is not None]
    if not handles:
        return output
    pool, index = handles[0].pool, handles[0].layer_index
    for p in handles:
        pool.validate_handle(p)
        if p.pool is not pool or p.layer_index != index:
            raise ValueError("同一packed batch必须读取同一KV池/层")
    max_blocks = max(len(p.block_table) for p in handles)
    tables = (
        meta[0]
        if meta
        else torch.tensor(
            [
                list(p.block_table) + [0] * (max_blocks - len(p.block_table))
                if p
                else [0] * max_blocks
                for p in past
            ],
            device=q.device,
            dtype=torch.int32,
        )
    )
    sizes = [p.num_tokens if p else 0 for p in past]
    if single:
        history, history_lse = flash_attn_with_kvcache(
            q[:, None],
            pool.storage[0, index],
            pool.storage[1, index],
            cache_seqlens=meta[1]
            if meta
            else torch.tensor(sizes, device=q.device, dtype=torch.int32),
            block_table=tables,
            softmax_scale=scale,
            causal=False,
            return_softmax_lse=True,
        )
        history, history_lse = history[:, 0], history_lse[:, :, 0].transpose(0, 1)
    else:
        cumulative = [0]
        for n in sizes:
            cumulative.append(cumulative[-1] + n)
        keys_cu = torch.tensor(cumulative, device=q.device, dtype=torch.int32)
        history, history_lse, diagnostic = flash_attn_varlen_func(
            q,
            pool.storage[0, index],
            pool.storage[1, index],
            cu,
            keys_cu,
            max(lengths),
            max(sizes),
            dropout_p=0.0,
            softmax_scale=scale,
            causal=False,
            block_table=tables,
            return_attn_probs=True,
        )
        if diagnostic.numel():
            raise RuntimeError("FlashAttention诊断矩阵不应在推理中分配")
    valid = (meta[1] if meta else torch.tensor(sizes, device=q.device))[owner] > 0
    history_lse = history_lse.masked_fill(~valid[None], float("-inf"))
    history = history.masked_fill(~valid[:, None, None], 0.0)
    total = torch.logaddexp(lse.float(), history_lse.float())
    a = (lse.float() - total).exp().transpose(0, 1)[..., None]
    b = (history_lse.float() - total).exp().transpose(0, 1)[..., None]
    return (output.float() * a + history.float() * b).to(q.dtype)


def _observe(q, offset, n, policy):
    if policy is None:
        return None
    end = offset + n
    window = min(n, policy.observation)
    if window == 1:
        return q[end - 1]
    # 仅使用当前请求本轮的后缀，不能跨越 packed 请求边界。
    return q[end - window : end].transpose(0, 1)


def attention_packed(layer, x, positions, past, lengths, cu, owner, backend, meta=None):
    pq, pk, pv = layer.project_qkv(x)
    q, gate = pq.view(-1, layer.num_heads, 2 * layer.head_dim).chunk(2, -1)
    q = layer.q_norm(q)
    k = layer.k_norm(pk.view(-1, layer.num_kv_heads, layer.head_dim))
    v = pv.view(-1, layer.num_kv_heads, layer.head_dim)
    q, k = layer.rotary_emb(positions, q, k)
    new = []
    if backend == "flash":
        if any(p is not None and not isinstance(p, Qwen35PagedKV) for p in past):
            raise ValueError("packed Flash需要分页历史")
        out = flash_packed_attention(
            q, k, v, past, lengths, cu, owner, layer.scale, meta
        )
        offset = 0
        for p, n in zip(past, lengths):
            new.append(
                Qwen35KVDelta(
                    p,
                    k[offset : offset + n].transpose(0, 1)[None],
                    v[offset : offset + n].transpose(0, 1)[None],
                    _observe(q, offset, n, getattr(layer, "compression", None)),
                )
            )
            offset += n
    else:
        offset = 0
        outputs = []
        for p, n in zip(past, lengths):
            handle = p
            if isinstance(p, Qwen35PagedKV):
                p = p.read()
            keys, values = (
                k[offset : offset + n].transpose(0, 1)[None],
                v[offset : offset + n].transpose(0, 1)[None],
            )
            old = 0 if p is None else p[0].shape[2]
            if p is not None:
                keys, values = (torch.cat((a, b), 2) for a, b in zip(p, (keys, values)))
            if getattr(layer, "compression", None):
                new.append(
                    Qwen35KVDelta(
                        handle,
                        keys[:, :, -n:],
                        values[:, :, -n:],
                        _observe(q, offset, n, layer.compression),
                    )
                )
            else:
                new.append((keys, values))
            query = q[offset : offset + n].transpose(0, 1)[None]
            scores = (
                query @ keys.repeat_interleave(layer.num_groups, 1).transpose(-1, -2)
            ) * layer.scale
            causal = (
                torch.arange(old + n, device=x.device)[None]
                > old + torch.arange(n, device=x.device)[:, None]
            )
            scores = scores.masked_fill(
                causal[None, None], torch.finfo(scores.dtype).min
            )
            output = scores.softmax(-1, dtype=torch.float32).to(
                q.dtype
            ) @ values.repeat_interleave(layer.num_groups, 1)
            outputs.append(output[0].transpose(0, 1))
            offset += n
        out = torch.cat(outputs)
    return layer.o_proj(
        out.reshape(len(x), -1) * gate.reshape(len(x), -1).sigmoid()
    ), new
