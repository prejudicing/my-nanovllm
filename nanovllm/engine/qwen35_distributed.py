"""单机多进程TP执行器；CPU Pipe传计划，Gloo/NCCL完成模型all_reduce。"""

# worker/通信边界必须将任意执行异常发送给协调者，并统一回滚或清理。
# ruff: noqa: BLE001

import tempfile
import traceback
from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nanovllm.engine.qwen35_executor import Qwen35RequestExecutor
from nanovllm.engine.qwen35_step_input import Qwen35StepInput, step_input


def checkpoint(manager):
    state = (
        list(manager._states),
        dict(manager._request_slots),
        deque(manager._free),
        list(manager._banks) if hasattr(manager, "_banks") else None,
        (manager.meter.count, manager.meter.removed)
        if hasattr(manager, "meter")
        else None,
    )
    kv = getattr(manager, "kv_pool", None)
    return state, (dict(kv._entries), deque(kv._free)) if kv is not None else None


def restore(manager, saved):
    (states, slots, free, banks, counts), pages = saved
    # worker 可能已提交压缩，但协调端采样失败，此时一起撤销收益。
    if counts is not None:
        manager.meter.count, manager.meter.removed = counts
    manager._states, manager._request_slots, manager._free = states, slots, free
    if banks is not None:
        manager._banks = banks
    if pages is not None:
        manager.kv_pool._entries, manager.kv_pool._free = pages


@dataclass
class StepSequence:
    token_ids: list[int]
    seq_id: int
    num_tokens: int
    num_cached_tokens: int
    num_scheduled_tokens: int
    step_input: Qwen35StepInput | None = None
    is_finished: bool = False

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("worker序列只提供本轮绝对位置切片")
        return self.token_ids[
            key.start - self.num_cached_tokens : key.stop
            - self.num_cached_tokens : key.step
        ]


def encode_sequences(seqs, is_prefill=True):
    rows = []
    for seq in seqs:
        start = seq.num_cached_tokens
        end = start + seq.num_scheduled_tokens
        row = dict(
            token_ids=list(seq[start:end]),
            seq_id=seq.seq_id,
            num_tokens=seq.num_tokens,
            num_cached_tokens=start,
            num_scheduled_tokens=seq.num_scheduled_tokens,
        )
        if is_prefill:
            row["step_input"] = step_input(seq, start, end)
            multimodal = getattr(seq, "multimodal_input", None)
            row["rope_delta"] = 0 if multimodal is None else multimodal.rope_delta
        rows.append(row)
    return rows


def decode_sequences(rows, is_prefill=True, rope_deltas=None):
    rope_deltas = {} if rope_deltas is None else rope_deltas
    result = []
    for row in rows:
        if len(row["token_ids"]) != row["num_scheduled_tokens"]:
            raise ValueError("worker消息只应包含本轮token")
        if is_prefill:
            rope_deltas[row["seq_id"]] = row["rope_delta"]
            prepared = row["step_input"]
        else:
            if row["seq_id"] not in rope_deltas:
                raise ValueError("decode请求尚未登记prefill元数据")
            start = row["num_cached_tokens"]
            delta = rope_deltas[row["seq_id"]]
            prepared = Qwen35StepInput(
                (
                    torch.arange(start, start + row["num_scheduled_tokens"]) + delta
                ).expand(3, -1)
            )
        result.append(
            StepSequence(
                row["token_ids"],
                row["seq_id"],
                row["num_tokens"],
                row["num_cached_tokens"],
                row["num_scheduled_tokens"],
                prepared,
            )
        )
    return result


def worker(
    connection, rank, size, init_method, backend, timeout, path, device, dtype, kwargs
):
    engine = None
    try:
        torch.set_num_threads(1)
        if torch.device(device).type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group(
            backend,
            init_method=init_method,
            rank=rank,
            world_size=size,
            timeout=timedelta(seconds=timeout),
        )
        from nanovllm.engine.qwen35_engine import Qwen35Engine

        engine = Qwen35Engine.from_pretrained(
            path,
            device=device,
            dtype=dtype,
            _tp_rank=rank,
            _tp_world_size=size,
            enable_multimodal=False,
            **kwargs,
        )
        connection.send(("ready", engine.cache_stats()))
        saved = None
        saved_ropes = None
        rope_deltas = {}
        pending_seqs = None
        while True:
            command, payload = connection.recv()
            if command == "plan":
                if saved is not None:
                    raise RuntimeError("上一轮尚未确认")
                saved = checkpoint(engine.executor.states)
                saved_ropes = dict(rope_deltas)
                try:
                    rows, prefill = payload
                    pending_seqs = decode_sequences(rows, prefill, rope_deltas)
                    rows = None
                    engine.executor._plan(pending_seqs, prefill)
                    connection.send(("ok", None))
                except Exception:
                    restore(engine.executor.states, saved)
                    rope_deltas = saved_ropes
                    saved_ropes = None
                    saved = None
                    connection.send(("error", traceback.format_exc()))
            elif command == "execute":
                try:
                    # 远端不采样；暂时提交的新版本只在finalize后才对下一轮可见。
                    engine.executor.execute(pending_seqs, prefill)
                    connection.send(("ok", None))
                except Exception:
                    traceback.print_exc()
                    restore(engine.executor.states, saved)
                    rope_deltas = saved_ropes
                    saved_ropes = None
                    saved = None
                    connection.send(("error", traceback.format_exc()))
            elif command == "abort":
                if saved is not None:
                    restore(engine.executor.states, saved)
                    rope_deltas = saved_ropes
                    saved_ropes = None
                    saved = None
                pending_seqs = None
                connection.send(("ok", None))
            elif command == "finalize":
                saved = None
                saved_ropes = None
                pending_seqs = None
                connection.send(("ok", None))
            elif command == "release":
                engine.executor.release(payload)
                rope_deltas.pop(payload, None)
                connection.send(("ok", None))
            elif command == "memory":
                connection.send(("ok", engine.memory_stats(reset_peak=payload)[0]))
            elif command == "exit":
                connection.send(("ok", None))
                break
            else:
                raise ValueError(f"未知worker命令：{command}")
    except Exception:
        traceback.print_exc()
        try:
            connection.send(("error", traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        if engine is not None:
            engine.close()
        if dist.is_initialized():
            dist.destroy_process_group()
        connection.close()


class Qwen35DistributedExecutor(Qwen35RequestExecutor):
    def __init__(self, local, connections, processes, timeout, directory):
        self.__dict__.update(local.__dict__)
        self.connections, self.processes = connections, processes
        self.timeout, self.directory = timeout, directory
        self._pending = None
        self._broken = False
        self._closed = False
        self.communication_protocol = "step-v2"

    def _send(self, command, payload=None):
        for connection in self.connections:
            connection.send((command, payload))

    def _receive(self, results=None):
        for connection in self.connections:
            if not connection.poll(self.timeout):
                raise TimeoutError("TP worker没有在期限内响应")
            status, value = connection.recv()
            if status not in ("ok", "ready"):
                raise RuntimeError(f"TP worker执行失败：\n{value}")

            if results is not None:
                results.append(value)

    def worker_memory_stats(self, reset_peak):
        results = []
        try:
            self._send("memory", reset_peak)
            self._receive(results)
        except Exception:
            self._broken = True
            self.close()
            raise
        return results

    def _stage(self, seqs, is_prefill):
        if self._closed or self._broken:
            raise RuntimeError("TP执行器已关闭或通信失败")
        self._plan(seqs, is_prefill)
        self._pending = checkpoint(self.states)
        self._send("plan", (encode_sequences(seqs, is_prefill), is_prefill))
        self._receive()
        self._send("execute")
        result = super()._stage(seqs, is_prefill)
        self._receive()
        return result

    def _commit(self, staged):
        super()._commit(staged)
        try:
            self._send("finalize")
            self._receive()
        except Exception:
            self._broken = True
            self.close()
            raise
        self._pending = None

    def _abort(self):
        if self._broken:
            self._pending = None
            return
        if self._pending is None:
            return
        restore(self.states, self._pending)
        self._pending = None
        try:
            self._send("abort")
            self._receive()
        except Exception:
            self._broken = True
            self.close()

    def execute(self, seqs, is_prefill):
        try:
            return super().execute(seqs, is_prefill)
        except Exception:
            self._abort()
            raise

    def run(self, seqs, is_prefill):
        try:
            return super().run(seqs, is_prefill)
        except Exception:
            self._abort()
            raise

    def release(self, seq_id):
        if not self._closed and not self._broken:
            try:
                self._send("release", seq_id)
                self._receive()
            except Exception:
                self._broken = True
                self.close()
                raise
        return super().release(seq_id)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if not self._broken:
                self._send("exit")
                self._receive()
        except Exception:
            self._broken = True
        finally:
            # 图内的 all_reduce 持有 NCCL 通信资源，必须先销毁图再关闭进程组。
            super().close()
            if self._broken:
                for process in self.processes:
                    if process.is_alive():
                        process.terminate()
            if dist.is_initialized():
                dist.destroy_process_group()
            for process in self.processes:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
            for connection in self.connections:
                connection.close()
            self.directory.cleanup()


def launch(
    engine_class,
    path,
    device,
    dtype,
    size,
    backend,
    timeout,
    enable_multimodal,
    image_min_pixels,
    image_max_pixels,
    kwargs,
):
    if dist.is_initialized():
        raise RuntimeError("当前进程已有分布式进程组，请先关闭其他TP引擎")
    if size < 2 or timeout <= 0:
        raise ValueError("TP进程数至少为2，timeout必须为正数")
    device = torch.device(device)
    if device.type == "cuda":
        base = device.index or 0
        if torch.cuda.device_count() < base + size:
            raise ValueError(
                f"TP={size}需要{size}张可见GPU，本机仅{torch.cuda.device_count()}张"
            )
        devices = [f"cuda:{base + i}" for i in range(size)]
        backend = backend or "nccl"
    elif device.type == "cpu":
        devices = ["cpu"] * size
        backend = backend or "gloo"
    else:
        raise ValueError("TP仅支持CPU/Gloo或CUDA/NCCL")
    if backend not in ("gloo", "nccl") or (device.type == "cpu" and backend != "gloo"):
        raise ValueError("分布式backend与设备不兼容")
    if kwargs.get("cuda_graph") and backend != "nccl":
        raise ValueError("多卡 CUDA Graph 需要 NCCL")
    import json
    from types import SimpleNamespace

    from nanovllm.engine.qwen35_tp import validate_tp

    raw = json.loads((Path(path) / "config.json").read_text())
    validate_tp(SimpleNamespace(**raw.get("text_config", raw)), size)
    directory = tempfile.TemporaryDirectory(prefix="nanovllm-qwen35-tp-")
    init_method = (Path(directory.name) / "rendezvous").as_uri()
    context = mp.get_context("spawn")
    connections, processes = [], []
    engine = None
    try:
        for rank in range(1, size):
            parent, child = context.Pipe()
            process = context.Process(
                target=worker,
                args=(
                    child,
                    rank,
                    size,
                    init_method,
                    backend,
                    timeout,
                    str(path),
                    devices[rank],
                    dtype,
                    kwargs,
                ),
            )
            process.start()
            child.close()
            connections.append(parent)
            processes.append(process)
        if device.type == "cuda":
            torch.cuda.set_device(devices[0])
        dist.init_process_group(
            backend,
            init_method=init_method,
            rank=0,
            world_size=size,
            timeout=timedelta(seconds=timeout),
        )
        engine = engine_class.from_pretrained(
            path,
            device=devices[0],
            dtype=dtype,
            _tp_rank=0,
            _tp_world_size=size,
            enable_multimodal=enable_multimodal,
            image_min_pixels=image_min_pixels,
            image_max_pixels=image_max_pixels,
            **kwargs,
        )
        executor = Qwen35DistributedExecutor(
            engine.executor, connections, processes, timeout, directory
        )
        executor._receive()
        engine.executor = executor
        engine.scheduler.executor = executor
        engine.tensor_parallel_size = size
        return engine
    except Exception:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        if engine is not None:
            engine.close()
        if dist.is_initialized():
            dist.destroy_process_group()
        for connection in connections:
            connection.close()
        directory.cleanup()
        raise
