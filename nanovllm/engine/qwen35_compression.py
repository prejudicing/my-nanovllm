"""Periodic query-window selection. Keep positions implicit in already rotated keys."""

from dataclasses import dataclass
from time import perf_counter

import torch

from nanovllm.layers.qwen35_paged_kv import Qwen35KVDelta


@dataclass(frozen=True)
class Compression:
    keep: int
    recent: int
    interval: int
    pool_width: int = 7
    backend: str = "reference"
    observation: int = 1
    sink: int = 0
    layer_selection: str = "independent"

    def __post_init__(self):
        if self.layer_selection not in ("independent", "max", "rank"):
            raise ValueError("layer_selection 仅支持 independent、max 或 rank")
        if self.backend not in ("reference", "triton"):
            raise ValueError("压缩 backend 仅支持 reference 或 triton")
        if (
            type(self.pool_width) is not int
            or self.pool_width < 1
            or self.pool_width % 2 == 0
        ):
            raise ValueError("pool_width需要为正奇数")
        if (
            not all(
                type(x) is int and x > 0
                for x in (self.keep, self.recent, self.interval)
            )
            or self.recent >= self.keep
        ):
            raise ValueError("需要 0 < recent < keep，interval > 0")

        if (
            type(self.observation) is not int
            or not 1 <= self.observation <= self.recent
        ):
            raise ValueError("观察窗口必须在 1 到 recent 之间")
        if type(self.sink) is not int or not 0 <= self.sink <= self.keep - self.recent:
            raise ValueError("保护前缀不能超过历史预算")

    @property
    def trigger(self):
        return self.keep + self.interval

    def pages(self, size):
        # Publish to fresh pages so that abort (including remote TP abort) is metadata-only.
        return (self.trigger - 2 + size) // size + (self.keep + size - 1) // size

    def select(self, layers):
        # Batch layers and GQA groups. K/V: [layers, kv_heads, tokens, dim].
        # Same block table for every Full Attention layer. Gather it once.
        if layers[0].past is not None:
            p = layers[0].past
            indices = torch.tensor(p.block_table, device=p.pool.storage.device)
            history = (
                p.pool.storage.index_select(2, indices)
                .flatten(2, 3)[:, :, : p.num_tokens]
                .transpose(2, 3)
            )
            k, v = (
                torch.cat((old, torch.cat([getattr(d, name) for d in layers])), 2)
                for old, name in zip(history, ("key", "value"))
            )
        else:
            k, v = (
                torch.cat([getattr(d, name) for d in layers])
                for name in ("key", "value")
            )
        return self.rank(layers, k, v)

    def rank(self, layers, k, v):
        for d in layers:
            if (
                not isinstance(d, Qwen35KVDelta)
                or d.query is None
                or d.query.ndim not in (2, 3)
                or d.query_count != min(self.observation, d.key.shape[2])
                or d.query.shape[0] % k.shape[1]
                or d.query.shape[-1] != k.shape[-1]
            ):
                raise ValueError("压缩需要 packed 路径提供与 KV 匹配的 Query 窗口")

        num_layers, h, _, d = k.shape
        q = torch.stack([x.query for x in layers]).reshape(num_layers, h, -1, d)
        scores = (q.float() @ k.float().transpose(-1, -2)) * (d**-0.5)
        best = self.best_indices(scores, layers[0].query_count, num_layers)

        def pack(t):
            return torch.cat(
                (
                    t.gather(2, best[..., None].expand(-1, -1, -1, d)),
                    t[:, :, -self.recent :],
                ),
                2,
            )

        return tuple(zip(pack(k).split(1), pack(v).split(1)))

    def best_indices(self, scores, window=1, num_layers=1):
        """两种后端共享同一套 GQA 评分、邻域平滑和 Top-K 规则。"""
        # 每个 Query 头内按时间排列。早期 Query 看不到窗口内更晚的 K。
        # 只遮住最后 W 列，避免为完整历史生成三角掩码。
        if window > 1:
            tail = scores[..., -window:].unflatten(2, (-1, window))
            future = torch.ones(
                window, window, dtype=torch.bool, device=scores.device
            ).triu(1)
            tail.masked_fill_(future, float("-inf"))
        importance = scores.softmax(-1).mean(2)
        importance = importance[:, :, : -self.recent]
        if self.pool_width > 1:
            importance = torch.nn.functional.avg_pool1d(
                importance,
                self.pool_width,
                1,
                self.pool_width // 2,
                count_include_pad=False,
            )
        if self.layer_selection != "independent":
            # 按请求和 KV 头独立聚合，不能将不同请求的历史混在一起。
            # 自首次压缩起，同一 KV 头各层始终共享原始位置，才能比较物理下标。
            per_layer = importance.unflatten(0, (-1, num_layers))
            if self.layer_selection == "max":
                mass = per_layer.sum(-1, keepdim=True).clamp_min(1e-12)
                importance = (per_layer / mass).amax(1)
            else:
                # 层内名次从 0 开始。优先最好名次，再用平均名次打破平局。
                order = per_layer.argsort(dim=-1, descending=True, stable=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(
                    -1,
                    order,
                    torch.arange(order.size(-1), device=order.device).expand_as(order),
                )
                importance = -ranks.amin(1).float() - ranks.float().mean(
                    1
                ) / order.size(-1)
        # 前缀始终按时间顺序保留，下一轮仍位于物理序列开头。
        if self.sink:
            importance[..., : self.sink] = float("inf")
        selected = (
            importance.topk(self.keep - self.recent, sorted=False)
            .indices.sort(-1)
            .values
        )
        if self.layer_selection != "independent":
            selected = selected.repeat_interleave(num_layers, dim=0)
        return selected


class CompressionMeter:
    def __init__(self):
        self.events = []
        self.ms = 0.0
        self.publish_ms = 0.0
        self.publications = []
        self.count = self.removed = 0

    def measure(self, policy, layers):
        device = layers[0].key.device
        if device.type == "cuda":
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
        start = perf_counter()
        pairs = policy.select(layers)
        if device.type == "cuda":
            b.record()
            self.events.append((a, b))
            if len(self.events) > 64 and self.events[0][1].query():
                first, last = self.events.pop(0)
                self.ms += first.elapsed_time(last)
        else:
            self.ms += (perf_counter() - start) * 1000
        return pairs

    def publish(self, pool, updates, replace, compact=None):
        cuda = pool.storage.is_cuda
        if cuda:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
        start = perf_counter()
        handles = pool.append_many(updates, replace, compact=compact)
        if cuda:
            b.record()
            self.publications.append((a, b))
            if len(self.publications) > 64 and self.publications[0][1].query():
                first, last = self.publications.pop(0)
                self.publish_ms += first.elapsed_time(last)
        else:
            self.publish_ms += (perf_counter() - start) * 1000
        return handles

    def report(self):
        for a, b in self.publications:
            b.synchronize()
            self.publish_ms += a.elapsed_time(b)
        self.publications.clear()
        for a, b in self.events:
            b.synchronize()
            self.ms += a.elapsed_time(b)
        self.events.clear()
        return dict(
            compressions=self.count,
            removed_tokens=self.removed,
            selection_pack_ms=self.ms,
            compression_batch_write_ms=self.publish_ms,
        )
