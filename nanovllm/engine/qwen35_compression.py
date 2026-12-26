"""Periodic latest-query selection. Keep positions implicit in already rotated keys."""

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

    def __post_init__(self):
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
            if not isinstance(d, Qwen35KVDelta) or d.query is None:
                raise ValueError("压缩需要packed路径提供最新Query")

        num_layers, h, _, d = k.shape
        q = torch.stack([x.query for x in layers]).reshape(num_layers, h, -1, d)
        scores = (q.float() @ k.float().transpose(-1, -2)) * (d**-0.5)
        best = self.best_indices(scores)

        def pack(t):
            return torch.cat(
                (
                    t.gather(2, best[..., None].expand(-1, -1, -1, d)),
                    t[:, :, -self.recent :],
                ),
                2,
            )

        return tuple(zip(pack(k).split(1), pack(v).split(1)))

    def best_indices(self, scores):
        """两种后端共享同一套 GQA 评分、邻域平滑和 Top-K 规则。"""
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
        return (
            importance.topk(self.keep - self.recent, sorted=False)
            .indices.sort(-1)
            .values
        )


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
