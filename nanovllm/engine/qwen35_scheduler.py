"""混合模型参考调度器：请求生命周期与混合状态池协同管理。"""

from collections import deque
from dataclasses import dataclass

from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.qwen35_executor import Qwen35RequestExecutor


@dataclass(slots=True)
class Qwen35RequestOutput:
    seq_id: int
    token_ids: list[int]
    finish_reason: str


class Qwen35Scheduler:
    def __init__(
        self,
        executor: Qwen35RequestExecutor,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        eos_token_ids=(),
    ):
        if min(max_num_seqs, max_num_batched_tokens) <= 0:
            raise ValueError("调度请求数和Prefill预算必须为正数")
        self.executor = executor
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos_token_ids = set(eos_token_ids)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.requests: dict[int, Sequence] = {}

    def add(self, seq: Sequence):
        if seq.seq_id in self.requests or seq.is_finished:
            raise ValueError("不能重复提交或重新提交已完成请求")
        if seq.num_cached_tokens or seq.block_table:
            raise ValueError("新请求必须没有缓存进度或原分页块表")
        self.requests[seq.seq_id] = seq
        self.waiting.append(seq)

    def is_finished(self):
        return not self.waiting and not self.running

    def schedule(self):
        selected, tokens, new_slots = [], 0, 0
        # 只形成计划，不提前移动队列；前向失败时可以直接撤销计划。
        for seq in self.waiting:
            if len(selected) == self.max_num_seqs:
                break
            remaining = self.max_num_batched_tokens - tokens
            if remaining == 0:
                break
            needs_slot = not self.executor.states.contains(seq.seq_id)
            if needs_slot and new_slots >= self.executor.states.num_free:
                break
            needed = seq.num_tokens - seq.num_cached_tokens
            if needed <= 0:
                raise RuntimeError("等待请求没有待计算token")
            if selected and needed > remaining:
                break
            policy = getattr(
                getattr(self.executor.states, "plan", None), "compression", None
            )
            if policy:
                state = self.executor.states.get(seq.seq_id)
                limit = policy.trigger - (state.kv_length if state else 0)
                remaining = min(remaining, limit)
            seq.num_scheduled_tokens = min(needed, remaining)
            seq.is_prefill = True
            tokens += seq.num_scheduled_tokens
            new_slots += int(needs_slot)
            selected.append(seq)
            if seq.num_scheduled_tokens < needed:
                break
        if selected:
            return selected, True
        for seq in list(self.running)[: self.max_num_seqs]:
            seq.num_scheduled_tokens = 1
            seq.is_prefill = False
            selected.append(seq)
        if not selected and self.waiting:
            raise RuntimeError(
                "等待请求无法取得slot且没有可运行请求；状态占用与队列不一致"
            )
        return selected, False

    def abort(self, seqs):
        for seq in seqs:
            seq.num_scheduled_tokens = 0

    def _finish(self, seq, reason):
        if seq in self.waiting:
            self.waiting.remove(seq)
        if seq in self.running:
            self.running.remove(seq)
        self.executor.release(seq.seq_id)
        self.requests.pop(seq.seq_id)
        seq.status = SequenceStatus.FINISHED
        seq.num_cached_tokens = seq.num_scheduled_tokens = 0
        seq.block_table.clear()
        if hasattr(seq, "multimodal_input"):
            seq.multimodal_input = None
        return Qwen35RequestOutput(seq.seq_id, seq.completion_token_ids, reason)

    def postprocess(self, seqs, token_ids, is_prefill):
        if len(seqs) != len(token_ids):
            raise ValueError("采样结果数量与本轮请求不一致")
        # 先验证整轮，再更新Sequence，防止检查到第二条才发现进度不一致。
        queue = self.waiting if is_prefill else self.running
        for seq, token in zip(seqs, token_ids):
            state = self.executor.states.get(seq.seq_id)
            if (
                seq not in queue
                or state is None
                or seq.num_scheduled_tokens <= 0
                or state.num_tokens != seq.num_cached_tokens + seq.num_scheduled_tokens
            ):
                raise RuntimeError("模型状态与调度计划不一致")
            if (
                not isinstance(token, int)
                or not 0 <= token < self.executor.model.config.vocab_size
            ):
                raise ValueError("采样器返回了无效token")
        finished = []
        for seq, token in zip(seqs, token_ids):
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # 页池在整轮提交成功后发布块表；这里同步CPU请求元数据。
            block_table = getattr(self.executor.states, "block_table", None)
            if block_table is not None:
                seq.block_table[:] = block_table(seq.seq_id)
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            if is_prefill:
                self.waiting.remove(seq)
                self.running.append(seq)
                seq.status = SequenceStatus.RUNNING
            seq.append_token(token)
            if not seq.ignore_eos and token in self.eos_token_ids:
                finished.append(self._finish(seq, "eos"))
            elif seq.num_completion_tokens >= seq.max_tokens:
                finished.append(self._finish(seq, "max_tokens"))
        return finished

    def cancel(self, seq_id):
        seq = self.requests.get(seq_id)
        return None if seq is None else self._finish(seq, "cancelled")

    def preempt(self, seq_id):
        seq = self.requests.get(seq_id)
        if seq is None or not self.executor.states.contains(seq_id):
            return False
        self.executor.release(seq_id)
        seq.num_cached_tokens = seq.num_scheduled_tokens = 0
        seq.block_table.clear()
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.waiting:
            self.waiting.remove(seq)
        self.waiting.appendleft(seq)
        return True
