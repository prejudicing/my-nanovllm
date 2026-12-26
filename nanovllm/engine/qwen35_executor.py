"""Qwen3.5执行器：批量或逐请求前向，统一管理每请求状态提交。"""

from collections import deque

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen35 import Qwen35ForCausalLM, Qwen35ModelState


class Qwen35RequestStateManager:
    """slot是状态对象的管理槽，并非预分配的GPU张量池。"""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("状态容量必须为正数")
        self.capacity = capacity
        self._free = deque(range(capacity))
        self._request_slots: dict[int, int] = {}
        self._states: list[Qwen35ModelState | None] = [None] * capacity

    @property
    def num_active(self):
        return len(self._request_slots)

    @property
    def num_free(self):
        return len(self._free)

    def contains(self, seq_id: int):
        return seq_id in self._request_slots

    def reserve(self, seq_id: int) -> int:
        if self.contains(seq_id):
            return self._request_slots[seq_id]
        if not self._free:
            raise RuntimeError("请求状态slot不足，需要先完成、取消或抢占其他请求")
        slot = self._free.popleft()
        self._request_slots[seq_id] = slot
        return slot

    def get(self, seq_id: int) -> Qwen35ModelState | None:
        slot = self._request_slots.get(seq_id)
        return None if slot is None else self._states[slot]

    def commit(self, seq_id: int, state: Qwen35ModelState):
        self.commit_many([(seq_id, state)])

    def _validate_updates(self, updates):
        if len({seq_id for seq_id, _ in updates}) != len(updates):
            raise ValueError("同一请求不能重复提交")
        for seq_id, state in updates:
            if seq_id not in self._request_slots:
                raise ValueError("请求尚未预留slot")
            if not isinstance(state, Qwen35ModelState) or state.num_tokens <= 0:
                raise ValueError("只能提交有效的模型状态")

    def commit_many(self, updates):
        self._validate_updates(updates)
        for seq_id, state in updates:
            self._states[self._request_slots[seq_id]] = state

    def release(self, seq_id: int) -> bool:
        slot = self._request_slots.pop(seq_id, None)
        if slot is None:
            return False
        # 去掉本管理器持有的GPU张量引用，slot才能安全交给下一条请求。
        self._states[slot] = None
        self._free.append(slot)
        return True

    def clear(self):
        self._states = [None] * self.capacity
        self._request_slots.clear()
        self._free = deque(range(self.capacity))

    def close(self):
        self.clear()


class Qwen35RequestExecutor:
    """本轮接收Sequence列表，返回同序采样结果；batching控制是否共享前向。

    独立执行器默认逐请求，Engine默认开启batching。slot不代表总显存容量检查。
    不修改Sequence字段，由外部调度/后处理负责推进进度和追加token。
    """

    def __init__(
        self,
        model: Qwen35ForCausalLM,
        max_requests: int,
        greedy: bool = False,
        state_manager=None,
        attention_backend="reference",
    ):
        self.model = model.eval()
        if state_manager is not None and state_manager.capacity != max_requests:
            raise ValueError("状态管理器容量与执行器不一致")
        self.states = (
            state_manager
            if state_manager is not None
            else Qwen35RequestStateManager(max_requests)
        )
        self.greedy = greedy
        if attention_backend not in ("reference", "flash"):
            raise ValueError("未知Attention后端")
        if (
            attention_backend == "flash"
            and getattr(self.states, "kv_pool", None) is None
        ):
            raise ValueError("Flash执行器需要分页KV池")
        self.attention_backend = attention_backend
        self.batching = False
        self.packed = True

    def _batch_forward(self, plans, device, is_prefill):
        if self.packed:
            return self._packed_forward(plans, device, is_prefill)
        from nanovllm.engine.qwen35_step_input import step_input

        lengths = [len(tokens) for _, tokens, _, _ in plans]
        width = max(lengths)
        ids = torch.zeros(len(plans), width, dtype=torch.long, device=device)
        positions = torch.zeros(3, len(plans), width, dtype=torch.long, device=device)
        steps = []
        for i, (seq, tokens, old, end) in enumerate(plans):
            n = len(tokens)
            ids[i, :n] = torch.tensor(tokens, device=device)
            step = step_input(seq, end - n, end)
            steps.append(step)
            positions[:, i, :n] = (
                step.positions if step else torch.arange(end - n, end).expand(3, -1)
            ).to(device)
        embeds = self.model.model.embed_tokens(ids)
        for i, step in enumerate(steps):
            if step is not None and step.image_features is not None:
                embeds[i, step.image_offsets.to(device)] = step.image_features.to(
                    device=device, dtype=embeds.dtype
                )
        result = self.model(
            ids,
            positions=positions,
            state=[p[2] for p in plans],
            batch_lengths=lengths,
            inputs_embeds=embeds,
            attention_backend=self.attention_backend,
        )
        if len(result.states) != len(plans) or any(
            s.num_tokens != p[3] for s, p in zip(result.states, plans)
        ):
            raise RuntimeError("批量模型状态进度不一致")
        return result.logits, [(p[0].seq_id, s) for p, s in zip(plans, result.states)]

    def _packed_forward(self, plans, device, is_prefill):
        from nanovllm.engine.qwen35_step_input import step_input

        lengths = [len(p[1]) for p in plans]
        ids = torch.tensor(
            [token for p in plans for token in p[1]], device=device, dtype=torch.long
        )
        parts = []
        steps = []
        for seq, tokens, old, end in plans:
            start = end - len(tokens)
            step = step_input(seq, start, end)
            parts.append(
                step.positions
                if step is not None
                else torch.arange(start, end).expand(3, -1)
            )
            steps.append(step)
        positions = torch.cat(parts, 1).to(device)
        embeds = self.model.model.embed_tokens(ids)
        offset = 0
        for n, step in zip(lengths, steps):
            if step is not None and step.image_features is not None:
                embeds[offset + step.image_offsets.to(device)] = step.image_features.to(
                    device=device, dtype=embeds.dtype
                )
            offset += n
        graphs = getattr(self, "graphs", None)
        if (
            # TP worker 的精简序列没有 is_prefill。以同一轮调度消息为准，
            # 避免一个 rank 捕获图而另一端执行普通前向。
            graphs
            and not is_prefill
            and max(lengths) == 1
            and all(p[2] is not None for p in plans)
        ):
            result = graphs.run(embeds, positions, [p[2] for p in plans])
        else:
            result = self.model(
                ids,
                positions=positions,
                state=[p[2] for p in plans],
                batch_lengths=lengths,
                inputs_embeds=embeds,
                attention_backend=self.attention_backend,
            )
        if len(result.states) != len(plans) or any(
            s.num_tokens != p[3] for s, p in zip(result.states, plans)
        ):
            raise RuntimeError("packed模型状态进度不一致")
        return result.logits, [(p[0].seq_id, s) for p, s in zip(plans, result.states)]

    def _plan(self, seqs: list[Sequence], is_prefill: bool):
        if not seqs or len({seq.seq_id for seq in seqs}) != len(seqs):
            raise ValueError("本轮请求列表应非空，且同一请求不能重复出现")
        plans = []
        for seq in seqs:
            if seq.is_finished:
                raise ValueError("不能执行已完成请求")
            old_state = self.states.get(seq.seq_id)
            start = 0 if old_state is None else old_state.num_tokens
            if seq.num_cached_tokens != start:
                raise ValueError(
                    "Sequence缓存进度与完整模型状态不一致；不能只复用KV前缀或只重置计数"
                )
            count = seq.num_scheduled_tokens
            if count <= 0 or start + count > seq.num_tokens:
                raise ValueError("本轮计算量必须为正且不能超过已有token范围")
            if not is_prefill and (
                old_state is None or count != 1 or start != seq.num_tokens - 1
            ):
                raise ValueError("Decode需要已有状态，且仅安排最新一个token")
            end = start + count
            if end > self.model.config.max_position_embeddings:
                raise ValueError("请求超过模型长度限制")
            tokens = seq[start:end]
            if len(tokens) != count:
                raise ValueError("参考执行器需要主进程中的完整token历史")
            plans.append((seq, tokens, old_state, end))
        new_count = sum(not self.states.contains(seq.seq_id) for seq in seqs)
        if new_count > self.states.num_free:
            raise RuntimeError("本轮所需请求状态slot超过剩余容量；未执行模型")
        return plans

    @torch.inference_mode()
    def _stage(self, seqs: list[Sequence], is_prefill: bool):
        plans = self._plan(seqs, is_prefill)
        new_requests, staged, logits = [], [], []
        try:
            for seq, _, _, _ in plans:
                if not self.states.contains(seq.seq_id):
                    self.states.reserve(seq.seq_id)
                    new_requests.append(seq.seq_id)
            device = self.model.model.embed_tokens.weight.device
            if self.batching:
                combined, staged = self._batch_forward(plans, device, is_prefill)
                return combined, staged, new_requests
            for seq, tokens, old_state, end in plans:
                input_ids = torch.tensor([tokens], dtype=torch.int64, device=device)
                from nanovllm.engine.qwen35_step_input import step_input, embed_step

                step = step_input(seq, end - len(tokens), end)
                extra_inputs = (
                    {} if step is None else embed_step(self.model, input_ids, step)
                )
                result = self.model(
                    input_ids,
                    state=old_state,
                    attention_backend=self.attention_backend,
                    **extra_inputs,
                )
                if (
                    not isinstance(result.state, Qwen35ModelState)
                    or result.state.num_tokens != end
                ):
                    raise RuntimeError("模型返回的状态进度与本轮计划不一致")
                staged.append((seq.seq_id, result.state))
                # clone避免一个末尾视图持有整个Prefill的词表输出。
                logits.append(result.logits[0, -1].clone())
            combined = torch.stack(logits)
        except Exception:
            # 本轮全部成功前不提交：中途出错时，旧请求状态仍可重试。
            for seq_id in new_requests:
                self.states.release(seq_id)
            raise
        return combined, staged, new_requests

    def _commit(self, staged):
        self.states.commit_many(staged)

    @torch.inference_mode()
    def execute(self, seqs: list[Sequence], is_prefill: bool) -> torch.Tensor:
        logits, staged, new_requests = self._stage(seqs, is_prefill)
        try:
            self._commit(staged)
        except Exception:
            for seq_id in new_requests:
                self.states.release(seq_id)
            raise
        return logits

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        logits, staged, new_requests = self._stage(seqs, is_prefill)
        try:
            if self.greedy:
                tokens = logits.argmax(dim=-1)
            else:
                temperatures = torch.tensor(
                    [seq.temperature for seq in seqs],
                    device=logits.device,
                    dtype=torch.float32,
                )
                probabilities = torch.softmax(
                    logits.float() / temperatures[:, None], dim=-1
                )
                tokens = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
            result = tokens.tolist()
            self._commit(staged)
        except Exception:
            for seq_id in new_requests:
                self.states.release(seq_id)
            raise
        return result

    def release(self, seq_id: int) -> bool:
        """结束、取消或抢占时调用；Sequence进度仍由调度器清理。"""
        return self.states.release(seq_id)

    def close(self):
        if hasattr(self, "graphs"):
            self.graphs.cache.clear()
        self.states.close()
