"""混合缓存字节规划、双缓冲线性状态池及可选分页Full Attention KV池。"""

from dataclasses import dataclass

import torch

from nanovllm.engine.qwen35_executor import Qwen35RequestStateManager
from nanovllm.layers.qwen35_linear_attention import Qwen35DeltaState
from nanovllm.models.qwen35 import Qwen35ModelState
from nanovllm.layers.qwen35_paged_kv import (
    Qwen35PagedKV,
    Qwen35PagedKVPool,
    Qwen35KVDelta,
)


@dataclass(frozen=True, slots=True)
class Qwen35CacheLayout:
    layer_types: tuple[str, ...]
    dtype: torch.dtype
    conv_channels: int
    conv_width: int
    value_heads: int
    key_head_dim: int
    value_head_dim: int
    kv_heads: int
    attention_head_dim: int
    block_size: int = 256

    @classmethod
    def from_config(cls, config, dtype, block_size=256):
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("缓存规划仅支持FP16/BF16/FP32投影精度")
        if block_size <= 0 or block_size % 256:
            raise ValueError("块大小需要是正的256倍数")
        kinds = tuple(config.layer_types)
        if (
            not kinds
            or len(kinds) != config.num_hidden_layers
            or set(kinds) - {"linear_attention", "full_attention"}
        ):
            raise ValueError("需要有效的混合层类型列表")
        layout = cls(
            kinds,
            dtype,
            2 * config.linear_num_key_heads * config.linear_key_head_dim
            + config.linear_num_value_heads * config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.num_key_value_heads,
            config.head_dim,
            block_size,
        )
        if (
            min(
                layout.conv_channels,
                layout.conv_width,
                layout.value_heads,
                layout.key_head_dim,
                layout.value_head_dim,
                layout.kv_heads,
                layout.attention_head_dim,
            )
            <= 0
        ):
            raise ValueError("缓存尺寸必须为正数")
        return layout

    @property
    def linear_layers(self):
        return tuple(
            i for i, kind in enumerate(self.layer_types) if kind == "linear_attention"
        )

    @property
    def full_layers(self):
        return tuple(
            i for i, kind in enumerate(self.layer_types) if kind == "full_attention"
        )

    @property
    def conv_bytes_per_request(self):
        return (
            len(self.linear_layers)
            * self.conv_channels
            * self.conv_width
            * self.dtype.itemsize
        )

    @property
    def recurrent_bytes_per_request(self):
        return (
            len(self.linear_layers)
            * self.value_heads
            * self.key_head_dim
            * self.value_head_dim
            * 4
        )

    @property
    def linear_bytes_per_request(self):
        return self.conv_bytes_per_request + self.recurrent_bytes_per_request

    @property
    def kv_bytes_per_token(self):
        return (
            2
            * len(self.full_layers)
            * self.kv_heads
            * self.attention_head_dim
            * self.dtype.itemsize
        )

    @property
    def kv_block_bytes(self):
        return self.block_size * self.kv_bytes_per_token


@dataclass(frozen=True, slots=True)
class Qwen35CachePlan:
    layout: Qwen35CacheLayout
    requested_capacity: int
    capacity: int
    max_model_len: int
    state_banks: int
    budget_bytes: int | None
    compression: object = None

    @classmethod
    def build(
        cls,
        layout,
        max_requests,
        max_model_len,
        budget_bytes=None,
        state_banks=2,
        compression=None,
    ):
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in (max_requests, max_model_len, state_banks)
        ):
            raise ValueError("容量、序列长度和状态bank数量必须为正数")
        if budget_bytes is not None and (
            not isinstance(budget_bytes, int)
            or isinstance(budget_bytes, bool)
            or budget_bytes <= 0
        ):
            raise ValueError("缓存预算必须为正数")
        blocks = (max_model_len + layout.block_size - 1) // layout.block_size
        if compression:
            blocks = (
                compression.pages(layout.block_size)
                if compression.trigger <= max_model_len
                else blocks
            )
        per_request = (
            state_banks * layout.linear_bytes_per_request
            + blocks * layout.kv_block_bytes
        )
        capacity = (
            max_requests
            if budget_bytes is None
            else min(max_requests, budget_bytes // per_request)
        )
        if capacity < 1:
            raise ValueError("缓存预算不足以容纳一条请求的状态和最大长度KV预留")
        return cls(
            layout,
            max_requests,
            capacity,
            max_model_len,
            state_banks,
            budget_bytes,
            compression,
        )

    @property
    def linear_pool_bytes(self):
        return self.capacity * self.state_banks * self.layout.linear_bytes_per_request

    @property
    def kv_reservation_bytes(self):
        blocks = (
            self.max_model_len + self.layout.block_size - 1
        ) // self.layout.block_size
        if self.compression:
            blocks = (
                self.compression.pages(self.layout.block_size)
                if self.compression.trigger <= self.max_model_len
                else blocks
            )
        return self.capacity * blocks * self.layout.kv_block_bytes

    def summary(self):
        return {
            "dtype": str(self.layout.dtype),
            "requested_capacity": self.requested_capacity,
            "capacity": self.capacity,
            "max_model_len": self.max_model_len,
            "state_banks": self.state_banks,
            "budget_bytes": self.budget_bytes,
            "conv_bytes_per_request": self.layout.conv_bytes_per_request,
            "recurrent_bytes_per_request": self.layout.recurrent_bytes_per_request,
            "linear_pool_bytes": self.linear_pool_bytes,
            "kv_bytes_per_token": self.layout.kv_bytes_per_token,
            "kv_block_bytes": self.layout.kv_block_bytes,
            "kv_reservation_bytes": self.kv_reservation_bytes,
            "planned_cache_bytes": self.linear_pool_bytes + self.kv_reservation_bytes,
        }


class Qwen35LinearStatePool(Qwen35RequestStateManager):
    """双bank预分配卷积/循环状态。get返回借用视图，不能当作长期快照。"""

    def __init__(self, plan: Qwen35CachePlan, device, paged_kv=False):
        if plan.state_banks != 2:
            raise ValueError("事务状态池需要两个bank")
        super().__init__(plan.capacity)
        self.plan = plan
        from nanovllm.engine.qwen35_compression import CompressionMeter

        self.meter = CompressionMeter()
        layout = plan.layout
        self.conv_pool = torch.empty(
            (
                2,
                len(layout.linear_layers),
                self.capacity,
                layout.conv_channels,
                layout.conv_width,
            ),
            device=device,
            dtype=layout.dtype,
        )
        self.recurrent_pool = torch.empty(
            (
                2,
                len(layout.linear_layers),
                self.capacity,
                layout.value_heads,
                layout.key_head_dim,
                layout.value_head_dim,
            ),
            device=device,
            dtype=torch.float32,
        )
        self.device = self.conv_pool.device
        self._banks = [0] * self.capacity
        self._closed = False
        self.kv_pool = None
        if paged_kv and layout.full_layers:
            blocks_per_request = (
                plan.kv_reservation_bytes // layout.kv_block_bytes // plan.capacity
            )
            self.kv_pool = Qwen35PagedKVPool(
                num_layers=len(layout.full_layers),
                num_blocks=plan.capacity * blocks_per_request,
                block_size=layout.block_size,
                num_kv_heads=layout.kv_heads,
                head_dim=layout.attention_head_dim,
                max_model_len=plan.max_model_len,
                dtype=layout.dtype,
                device=device,
            )

    @property
    def allocated_bytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (self.conv_pool, self.recurrent_pool)
            if t is not None
        )

    def reserve(self, seq_id):
        if self._closed:
            raise RuntimeError("状态池已关闭")
        return super().reserve(seq_id)

    def _validate(self, state, previous=None):
        physical = state.num_tokens if isinstance(state, Qwen35ModelState) else 0
        if self.plan.compression and previous:
            physical -= previous.num_tokens - previous.kv_length
        layout = self.plan.layout
        if (
            not isinstance(state, Qwen35ModelState)
            or not 0 < state.num_tokens <= self.plan.max_model_len
            or len(state.layers) != len(layout.layer_types)
        ):
            raise ValueError("模型状态层数或长度与状态池规划不符")
        for layer_id, (kind, item) in enumerate(zip(layout.layer_types, state.layers)):
            if kind == "linear_attention":
                if not isinstance(item, Qwen35DeltaState):
                    raise ValueError("线性层缺少双状态")
                expected = (
                    (
                        item.conv,
                        (1, layout.conv_channels, layout.conv_width),
                        layout.dtype,
                    ),
                    (
                        item.recurrent,
                        (
                            1,
                            layout.value_heads,
                            layout.key_head_dim,
                            layout.value_head_dim,
                        ),
                        torch.float32,
                    ),
                )
            else:
                if isinstance(item, Qwen35KVDelta):
                    if self.kv_pool is None or item.num_tokens != physical:
                        raise ValueError("KV后缀需要匹配的分页池和状态进度")
                    if item.past is not None:
                        if (
                            item.past.pool is not self.kv_pool
                            or item.past.layer_index
                            != layout.full_layers.index(layer_id)
                        ):
                            raise ValueError("KV后缀的历史来自错误的池或层")
                        self.kv_pool.validate_handle(item.past)
                    shape = (
                        1,
                        layout.kv_heads,
                        physical - item.start,
                        layout.attention_head_dim,
                    )
                    expected = (
                        (item.key, shape, layout.dtype),
                        (item.value, shape, layout.dtype),
                    )
                    for tensor, shape, dtype in expected:
                        if (
                            not isinstance(tensor, torch.Tensor)
                            or tensor.shape != shape
                            or shape[2] <= 0
                            or tensor.dtype != dtype
                            or tensor.device != self.device
                        ):
                            raise ValueError("KV后缀的形状、精度或设备不符")
                    continue
                if isinstance(item, Qwen35PagedKV):
                    if item.pool is not self.kv_pool or item.num_tokens != physical:
                        raise ValueError("分页KV句柄与状态池或进度不一致")
                    item = item.read()
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError("Full Attention层缺少KV状态")
                shape = (
                    1,
                    layout.kv_heads,
                    state.num_tokens,
                    layout.attention_head_dim,
                )
                expected = tuple((tensor, shape, layout.dtype) for tensor in item)
            for tensor, shape, dtype in expected:
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.shape != shape
                    or tensor.dtype != dtype
                    or tensor.device != self.device
                ):
                    raise ValueError("状态张量的形状、精度或设备与状态池不符")

    def _copy_to_bank(self, state, slot, bank):
        layers, linear_index = [], 0
        for kind, item in zip(self.plan.layout.layer_types, state.layers):
            if kind == "linear_attention":
                conv = self.conv_pool[bank, linear_index, slot]
                recurrent = self.recurrent_pool[bank, linear_index, slot]
                conv.copy_(item.conv[0])
                recurrent.copy_(item.recurrent[0])
                layers.append(
                    Qwen35DeltaState(conv.unsqueeze(0), recurrent.unsqueeze(0))
                )
                linear_index += 1
            else:
                # 暂存完整KV或新后缀；所有线性状态复制成功后再提交KV。
                layers.append(item)
        return Qwen35ModelState(tuple(layers), state.num_tokens)

    @torch.no_grad()
    def commit_many(self, updates):
        if self._closed:
            raise RuntimeError("状态池已关闭")
        self._validate_updates(updates)
        for seq_id, state in updates:
            self._validate(state, self.get(seq_id))
        prepared = []
        # 全部写入非活跃bank后再切换；中途失败不会覆盖当前有效状态。
        for seq_id, state in updates:
            slot = self._request_slots[seq_id]
            bank = 1 - self._banks[slot]
            prepared.append((slot, bank, self._copy_to_bank(state, slot, bank)))
        if self.kv_pool is not None:
            kv_updates = []
            replace = set()
            removed = 0
            policy = self.plan.compression
            compact = policy if policy and policy.backend == "triton" else None
            for seq_id, state in updates:
                pairs = tuple(state.layers[i] for i in self.plan.layout.full_layers)
                pairs = tuple(
                    pair.read() if isinstance(pair, Qwen35PagedKV) else pair
                    for pair in pairs
                )
                if policy and not all(
                    isinstance(pair, Qwen35KVDelta) for pair in pairs
                ):
                    raise ValueError("压缩只接受packed KV后缀")
                if policy and pairs[0].num_tokens >= policy.trigger:
                    removed += pairs[0].num_tokens - policy.keep
                    if compact is None:
                        pairs = self.meter.measure(policy, pairs)
                    replace.add(seq_id)
                kv_updates.append((seq_id, pairs))
            # KV仅写未提交后缀；复制失败时线性bank和KV元数据均保持旧版本。
            handles = (
                self.meter.publish(self.kv_pool, kv_updates, replace, compact)
                if replace
                else self.kv_pool.append_many(kv_updates)
            )
            for j, ((seq_id, _), (slot, bank, state)) in enumerate(
                zip(updates, prepared)
            ):
                layers = list(state.layers)
                for full_index, layer_id in enumerate(self.plan.layout.full_layers):
                    layers[layer_id] = handles[seq_id][full_index]
                prepared[j] = (
                    slot,
                    bank,
                    Qwen35ModelState(tuple(layers), state.num_tokens),
                )
            # 耗时记录所有尝试，只有整批写页成功才累计压缩收益。
            self.meter.count += len(replace)
            self.meter.removed += removed
        for slot, bank, state in prepared:
            self._banks[slot] = bank
            self._states[slot] = state

    def block_table(self, seq_id):
        return () if self.kv_pool is None else self.kv_pool.block_table(seq_id)

    def release(self, seq_id):
        if self.kv_pool is not None:
            self.kv_pool.release(seq_id)
        return super().release(seq_id)

    def clear(self):
        super().clear()
        self._banks = [0] * self.capacity
        if self.kv_pool is not None:
            self.kv_pool.clear()

    def close(self):
        self.clear()
        self.conv_pool = self.recurrent_pool = None
        if self.kv_pool is not None:
            self.kv_pool.close()
        self._closed = True
