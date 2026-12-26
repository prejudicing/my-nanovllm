"""按实际显存规划容量，多提交一个请求，验证满批 Decode 与排队释放。"""

import argparse
import json
from pathlib import Path
import sys

import torch
from benchmark_qwen35 import Qwen35Engine, measure_workload, source_fingerprint


def validate(trial, capacity):
    steps = trial["steps"]
    full = [
        s for s in steps if s["phase"] == "decode" and len(s["seq_ids"]) == capacity
    ]
    if len(full) != 15 or any(len(set(s["seq_ids"])) != capacity for s in full):
        raise RuntimeError("未连续完成满批 Decode")
    # 最后一条等待请求必须在先到的请求释放槽位后才开始 Prefill。
    first = set(full[0]["seq_ids"])
    if any(set(s["seq_ids"]) != first for s in full) or any(
        not set(s["seq_ids"]) <= first for s in steps[: steps.index(full[-1])]
    ):
        raise RuntimeError("满批请求在完成前被换出")
    if len(trial["requests"]) != capacity + 1 or not any(
        s["phase"] == "prefill" and set(s["seq_ids"]).isdisjoint(first)
        for s in steps[steps.index(full[-1]) + 1 :]
    ):
        raise RuntimeError("未观察到排队请求接替空闲槽")
    if trial["cache"]["active_slots"] or trial["cache"]["kv_used_blocks"]:
        raise RuntimeError("完成后有残留状态")
    if trial["metrics"]["peak_active_state_slots"] != capacity:
        raise RuntimeError("峰值与计划容量不符")
    return len(full)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--utilization", type=float, help="自动预算，默认为 0.70")
    budget.add_argument("--budget-mib", type=int, help="显式每卡缓存预算，单位 MiB")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--compressed", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.repeat < 1 or args.output.exists():
        p.error("请使用新路径，重复次数应为正")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    policy = (
        dict(backend="triton", keep=3072, recent=512, interval=1024)
        if args.compressed
        else None
    )
    report = dict(
        command=sys.argv,
        source=source_fingerprint(),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        trials=[],
    )
    limit = 512
    engine = Qwen35Engine.from_pretrained(
        args.model,
        tensor_parallel_size=args.tp,
        greedy=True,
        dtype=torch.bfloat16,
        max_model_len=16384,
        max_requests=limit,
        max_num_seqs=limit,
        max_num_batched_tokens=512,
        attention_backend="flash",
        use_paged_kv=True,
        compression=policy,
        cuda_graph=args.graph,
        gpu_memory_utilization=(0.70 if args.utilization is None else args.utilization)
        if args.budget_mib is None
        else None,
        cache_budget_bytes=args.budget_mib * 2**20
        if args.budget_mib is not None
        else None,
    )
    try:
        n = engine.cache_plan.capacity
        if n < 2:
            raise RuntimeError("容量不足 2，无法区分满批与单条排队请求")
        if n >= limit:
            raise RuntimeError("容量被脚本上限截断")
        report.update(capacity=n, cache=engine.cache_stats())
        print("capacity", n, flush=True)
        prompts = [[17, 392, 828, 72] * 2048 for _ in range(n + 1)]
        for _ in range(args.repeat):
            engine.executor.states.kv_pool.peak_blocks = 0
            start = engine.memory_stats(reset_peak=True)
            before = engine.cache_stats()["compressions"]
            trial = measure_workload(engine, prompts, 16)
            trial["after"] = engine.memory_stats()
            trial["full_decode_steps"] = validate(trial, n)
            # 满批和排队的最后一条请求各有 15 步 Decode。
            trial["graph_replays"] = [
                b["graph_replays"] - a["graph_replays"]
                for a, b in zip(start, trial["after"], strict=True)
            ]
            if trial["graph_replays"] != [30 if args.graph else 0] * args.tp:
                raise RuntimeError("Decode 重放次数异常")
            if trial["cache"]["compressions"] - before != (
                5 * (n + 1) if args.compressed else 0
            ):
                raise RuntimeError("压缩触发次数异常")
            report["trials"].append(trial)
            engine.completed.clear()
            print("verified", len(report["trials"]), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            json.dump(report, f)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
