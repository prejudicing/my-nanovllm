"""直接对分页历史和本轮后缀评分，保留结果只写入新分配的页。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _score(
    KV,
    Tail,
    Q,
    Pages,
    Scores,
    PAST: tl.constexpr,
    N: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    BLOCKS: tl.constexpr,
    OLD: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
):
    # 一个程序处理一个 Query 头与一个 token 分块，避免把全量 K 转成 FP32。
    i = tl.program_id(1)
    group = i // G
    head = group % H
    layer = (group // H) % L
    batch = group // (H * L)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    q = tl.load(Q + i * D + d, d < D, 0.0).to(tl.float32)
    page = tl.load(Pages + batch * OLD + t // P, t < PAST, 0).to(tl.int64)
    pos = ((layer * BLOCKS + page) * P + t % P) * H + head
    k = tl.load(
        KV + pos[:, None] * D + d[None, :], (t[:, None] < PAST) & (d[None, :] < D), 0.0
    )
    suffix = group * (N - PAST) + t - PAST
    new = tl.load(
        Tail + suffix[:, None] * D + d[None, :],
        (t[:, None] >= PAST) & (t[:, None] < N) & (d[None, :] < D),
        0.0,
    )
    key = tl.where(t[:, None] < PAST, k, new).to(tl.float32)
    dots = tl.sum(key * q[None, :], 1)
    tl.store(Scores + i * N + t, dots * (1.0 / tl.sqrt(float(D))), t < N)


@triton.jit
def _compact(
    KV,
    Tail,
    Pages,
    Dest,
    Indices,
    PAST: tl.constexpr,
    N: tl.constexpr,
    KEEP: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    P: tl.constexpr,
    BLOCKS: tl.constexpr,
    OLD: tl.constexpr,
    NEW: tl.constexpr,
    GROUPS: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
):
    # 每个 KV 头有自己的入选位置，但同一请求的所有层和头共享块表。
    group = tl.program_id(1)
    kind = tl.program_id(2)
    head = group % H
    layer = (group // H) % L
    batch = group // (H * L)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, BD)
    src = tl.load(Indices + group * KEEP + t, t < KEEP, 0)
    page = tl.load(Pages + batch * OLD + src // P, src < PAST, 0).to(tl.int64)
    base = (kind * L + layer) * BLOCKS
    pos = ((base + page) * P + src % P) * H + head
    valid = (t[:, None] < KEEP) & (d[None, :] < D)
    old = tl.load(
        KV + pos[:, None] * D + d[None, :], valid & (src[:, None] < PAST), 0.0
    )
    suffix = (kind * GROUPS + group) * (N - PAST) + src - PAST
    new = tl.load(
        Tail + suffix[:, None] * D + d[None, :], valid & (src[:, None] >= PAST), 0.0
    )
    dest = tl.load(Dest + batch * NEW + t // P, t < KEEP, 0).to(tl.int64)
    out = ((base + dest) * P + t % P) * H + head
    tl.store(
        KV + out[:, None] * D + d[None, :],
        tl.where(src[:, None] < PAST, old, new),
        valid,
    )


def compact_batch(pool, jobs, policy):
    """按历史与后缀长度分组，支持同轮多个请求同时达到压缩阈值。"""
    groups = {}
    for layers, blocks in jobs:
        first = layers[0]
        for layer in layers:
            if (
                layer.start != first.start
                or layer.query is None
                or layer.query.ndim not in (2, 3)
                or layer.query_count != min(policy.observation, layer.key.shape[2])
                or layer.query.shape[-1] != pool.head_dim
                or not layer.query.shape[0]
                or not layer.query.is_floating_point()
                or layer.query.shape[0] % pool.num_kv_heads
                or layer.query.device != pool.storage.device
            ):
                raise ValueError("分页压缩要求有效的最新 Query 和逐层对齐的历史")
        groups.setdefault((first.start, first.num_tokens), []).append((layers, blocks))
    for (past, length), batch in groups.items():
        _run(pool, batch, policy, past, length)


def _run(pool, jobs, policy, past, length):
    device = pool.storage.device
    b, num_layers, h, d = len(jobs), pool.num_layers, pool.num_kv_heads, pool.head_dim
    layers = [x for row, _ in jobs for x in row]
    q = torch.stack([x.query for x in layers]).reshape(b * num_layers * h, -1, d)
    g = q.shape[1]
    # 用一张紧凑的后缀缓冲承接来自不同投影、不同 stride 的切片。
    tail = torch.cat(
        [getattr(x, name) for name in ("key", "value") for x in layers]
    ).contiguous()
    old = torch.tensor(
        [row[0].past.block_table if past else (0,) for row, _ in jobs],
        device=device,
        dtype=torch.int32,
    )
    dest = torch.tensor(
        [blocks for _, blocks in jobs], device=device, dtype=torch.int32
    )
    scores = torch.empty(
        (b * num_layers, h, g, length), device=device, dtype=torch.float32
    )
    bd = triton.next_power_of_2(d)
    _score[(triton.cdiv(length, 16), b * num_layers * h * g)](
        pool.storage,
        tail,
        q,
        old,
        scores,
        past,
        length,
        num_layers,
        h,
        g,
        d,
        pool.block_size,
        pool.num_blocks,
        old.shape[1],
        bd,
        16,
    )
    best = policy.best_indices(scores, layers[0].query_count, num_layers)
    recent = torch.arange(length - policy.recent, length, device=device)
    selected = torch.cat((best, recent.expand(b * num_layers, h, -1)), -1)
    _compact[(triton.cdiv(policy.keep, 8), b * num_layers * h, 2)](
        pool.storage,
        tail,
        old,
        dest,
        selected,
        past,
        length,
        policy.keep,
        num_layers,
        h,
        d,
        pool.block_size,
        pool.num_blocks,
        old.shape[1],
        dest.shape[1],
        b * num_layers * h,
        bd,
        8,
    )
