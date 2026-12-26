"""分页KV存储；支持参考重建读取、Flash直接读取及仅提交新KV后缀。"""

from collections import deque
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Qwen35PagedKV:
    pool: "Qwen35PagedKVPool"
    seq_id: int
    generation: int
    layer_index: int
    num_tokens: int
    block_table: tuple[int, ...]

    def read(self):
        """返回独立的[1, KV头数, 历史长度, head_dim]张量对。"""
        return self.pool.read(self)


@dataclass(frozen=True, slots=True)
class Qwen35KVDelta:
    """本轮尚未提交的新KV，不持有连续历史；start由旧分页句柄决定。"""

    past: Qwen35PagedKV | None
    key: torch.Tensor
    value: torch.Tensor
    query: torch.Tensor | None = None

    @property
    def query_count(self):
        # Decode 或单 Query 仍为 [头, 维度]。多 Query 额外带一个时间维。
        if self.query is None:
            return 0
        return 1 if self.query.ndim == 2 else self.query.shape[1]

    @property
    def start(self):
        return 0 if self.past is None else self.past.num_tokens

    @property
    def num_tokens(self):
        return self.start + self.key.shape[2]


@dataclass(frozen=True, slots=True)
class _Entry:
    generation: int
    num_tokens: int
    blocks: tuple[int, ...]


class Qwen35PagedKVPool:
    """各Full Attention层共用块ID；请求之间暂不共享前缀块。

    append_many只写尚未提交的后缀。复制失败时不发布长度/块表，
    新分配的块全部归还；旧有效前缀和其他请求的缓存不受影响。
    """

    def __init__(
        self,
        *,
        num_layers,
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        max_model_len,
        dtype,
        device,
    ):
        dimensions = (
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            max_model_len,
        )
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in dimensions
        ):
            raise ValueError("分页KV各维度必须为正整数")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("分页KV仅支持FP16/BF16/FP32")
        self.num_layers, self.num_blocks, self.block_size = (
            num_layers,
            num_blocks,
            block_size,
        )
        self.num_kv_heads, self.head_dim = num_kv_heads, head_dim
        self.max_model_len = max_model_len
        self.storage = torch.empty(
            (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        self._free = deque(range(num_blocks))
        self._entries: dict[int, _Entry] = {}
        self._generation = 0
        self.peak_blocks = 0

    @property
    def allocated_bytes(self):
        return (
            0
            if self.storage is None
            else self.storage.numel() * self.storage.element_size()
        )

    @property
    def num_free_blocks(self):
        return len(self._free)

    @property
    def num_used_blocks(self):
        return self.num_blocks - len(self._free)

    def block_table(self, seq_id):
        entry = self._entries.get(seq_id)
        return () if entry is None else entry.blocks

    def _validate(self, updates, replace, compact=None):
        if self.storage is None:
            raise RuntimeError("分页KV池已关闭")
        if len({seq_id for seq_id, _ in updates}) != len(updates):
            raise ValueError("同一请求不能重复提交KV")
        plans = []
        for seq_id, layers in updates:
            if len(layers) != self.num_layers:
                raise ValueError("Full Attention缓存层数不符")
            length = None
            for layer_index, pair in enumerate(layers):
                delta = isinstance(pair, Qwen35KVDelta)
                if compact is not None and seq_id in replace and not delta:
                    raise ValueError("直接压缩只接受分页 KV 后缀")
                if delta:
                    if pair.past is not None:
                        self.validate_handle(pair.past)
                        if (
                            pair.past.seq_id != seq_id
                            or pair.past.layer_index != layer_index
                        ):
                            raise ValueError("KV后缀的历史句柄不属于当前请求或层")
                    old = self._entries.get(seq_id)
                    if pair.start != (0 if old is None else old.num_tokens):
                        raise ValueError("KV后缀起点与已提交长度不一致")
                    start = pair.start
                    pair = (pair.key, pair.value)
                else:
                    start = 0
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError("每层需要(K,V)张量对")
                for tensor in pair:
                    if (
                        not isinstance(tensor, torch.Tensor)
                        or tensor.ndim != 4
                        or tensor.shape[:2] != (1, self.num_kv_heads)
                        or tensor.shape[-1] != self.head_dim
                        or tensor.dtype != self.storage.dtype
                        or tensor.device != self.storage.device
                    ):
                        raise ValueError("分页KV张量形状、精度或设备不符")
                    if length is None:
                        length = start + tensor.shape[2]
                    if start + tensor.shape[2] != length or tensor.shape[2] == 0:
                        raise ValueError("各层K/V长度必须一致")
            old = self._entries.get(seq_id)
            if seq_id in replace:
                if compact is not None:
                    if length < compact.trigger or length > self.max_model_len:
                        raise ValueError("待压缩长度不合法")
                    length = compact.keep
                old = None
            start = 0 if old is None else old.num_tokens
            if not start <= length <= self.max_model_len or length == 0:
                raise ValueError("KV长度不能回退、为空或超过上限")
            blocks = (length + self.block_size - 1) // self.block_size
            old_blocks = () if old is None else old.blocks
            plans.append((seq_id, layers, old, start, length, blocks - len(old_blocks)))
        if sum(plan[-1] for plan in plans) > len(self._free):
            raise RuntimeError("分页KV物理块不足；本轮未写入缓存")
        return plans

    def _write_suffix(self, layers, blocks, start, end):
        # Compact replacement spans multiple pages. Scatter across every layer
        # together instead of launching two copies per page per layer.
        if start == 0 and end >= self.block_size and isinstance(layers[0], tuple):
            device = self.storage.device
            table = torch.tensor(blocks, device=device, dtype=torch.long)
            slots = (
                table[:, None] * self.block_size
                + torch.arange(self.block_size, device=device)
            ).flatten()[:end]
            for kind, items in enumerate(zip(*layers)):
                data = torch.cat(items).transpose(1, 2)
                self.storage[kind].flatten(1, 2).index_copy_(1, slots, data)
            return
        for layer_index, pair in enumerate(layers):
            source_start = pair.start if isinstance(pair, Qwen35KVDelta) else 0
            if isinstance(pair, Qwen35KVDelta):
                pair = (pair.key, pair.value)
            for logical_block in range(
                start // self.block_size, (end + self.block_size - 1) // self.block_size
            ):
                begin = max(start, logical_block * self.block_size)
                stop = min(end, (logical_block + 1) * self.block_size)
                if begin == stop:
                    continue
                offset = begin - logical_block * self.block_size
                block_id = blocks[logical_block]
                for kind, tensor in enumerate(pair):
                    # 输入[1,H,T,D] -> 池中的[token,H,D]。
                    self.storage[
                        kind, layer_index, block_id, offset : offset + stop - begin
                    ].copy_(
                        tensor[
                            0, :, begin - source_start : stop - source_start
                        ].transpose(0, 1)
                    )

    @torch.no_grad()
    def append_many(self, updates, replace=(), *, compact=None):
        """接收完整KV或KVDelta，只复制后缀；旧前缀被视为不可变。"""
        plans = self._validate(updates, replace, compact)
        jobs = []
        reserved, prepared, handles = [], {}, {}
        try:
            for seq_id, layers, old, start, length, needed in plans:
                added = tuple(self._free.popleft() for _ in range(needed))
                reserved.extend(added)
                self.peak_blocks = max(self.peak_blocks, self.num_used_blocks)
                blocks = (() if old is None else old.blocks) + added
                if old is None:
                    self._generation += 1
                generation = self._generation if old is None else old.generation
                if compact is not None and seq_id in replace:
                    jobs.append((layers, blocks))
                else:
                    self._write_suffix(layers, blocks, start, length)
                prepared[seq_id] = _Entry(generation, length, blocks)
                handles[seq_id] = tuple(
                    Qwen35PagedKV(self, seq_id, generation, i, length, blocks)
                    for i in range(self.num_layers)
                )
            if jobs:
                # 旧页仍属于原请求。整批写入成功前不发布新映射，失败只归还暂存页。
                from nanovllm.layers.qwen35_paged_compression import compact_batch

                compact_batch(self, jobs, compact)
        except Exception:
            self._free.extendleft(reversed(reserved))
            raise
        # 所有层、所有请求写入成功后才发布元数据。
        for seq_id in replace:
            if seq_id in self._entries:
                self._free.extend(self._entries[seq_id].blocks)
        self._entries.update(prepared)
        return handles

    def validate_handle(self, handle):
        entry = self._entries.get(handle.seq_id)
        if (
            self.storage is None
            or handle.pool is not self
            or entry is None
            or handle.generation != entry.generation
            or not 0 <= handle.layer_index < self.num_layers
            or not 0 < handle.num_tokens <= entry.num_tokens
            or handle.block_table != entry.blocks[: len(handle.block_table)]
            or len(handle.block_table)
            != (handle.num_tokens + self.block_size - 1) // self.block_size
        ):
            raise ValueError("分页KV句柄已失效或与请求块表不一致")

    def read(self, handle):
        self.validate_handle(handle)
        indices = torch.tensor(
            handle.block_table, dtype=torch.long, device=self.storage.device
        )
        # 只选择本请求、本层的物理块，移除最后一块尚未写入的尾部。
        data = self.storage[:, handle.layer_index].index_select(1, indices)
        data = data.flatten(1, 2)[:, : handle.num_tokens].transpose(1, 2)
        return data[0].unsqueeze(0), data[1].unsqueeze(0)

    def release(self, seq_id):
        entry = self._entries.pop(seq_id, None)
        if entry is None:
            return False
        self._free.extend(entry.blocks)
        return True

    def clear(self):
        self._entries.clear()
        self._free = deque(range(self.num_blocks))

    def close(self):
        self.clear()
        self.storage = None
