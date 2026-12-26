"""单配置独立进程测量。多卡按 rank 报告显存，计时轮内不插入显存采样。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch
from benchmark_qwen35 import Qwen35Engine, measure_workload, source_fingerprint
from nanovllm.utils.qwen35_benchmark import distribution


def gpu_state():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,driver_version,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).splitlines()


def profile_selection(engine, prompts):
    # 只在独立诊断轮重置 rank 0 峰值。参考路径包含选取结果，融合路径包含写页。
    meter = engine.executor.states.meter
    method = (
        "publish" if engine.cache_plan.compression.backend == "triton" else "measure"
    )
    original = getattr(meter, method)
    samples = []

    def measured(*args, **kwargs):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        samples.append(torch.cuda.max_memory_allocated() - start)
        return result

    with patch.object(meter, method, measured):
        measure_workload(engine, prompts, 2)
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    p.add_argument("--compressed", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument(
        "--compression-backend", choices=("reference", "triton"), default="reference"
    )
    p.add_argument("--utilization", type=float, help="省略时两卡合计或单卡固定 512 MiB")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    if args.output.exists() or min(args.warmup, args.repeat) < 1:
        p.error("请指定新文件，预热及重复次数需为正")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    report = dict(
        command=sys.argv,
        visible=os.getenv("CUDA_VISIBLE_DEVICES"),
        source=source_fingerprint(),
        gpu_before=gpu_state(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        nccl=torch.cuda.nccl.version(),
        trials=[],
    )
    prompts = [[17, 392, 828, 72] * 2048 for _ in range(2)]
    policy = (
        dict(
            keep=3072,
            recent=512,
            interval=1024,
            pool_width=7,
            backend=args.compression_backend,
        )
        if args.compressed
        else None
    )
    engine = Qwen35Engine.from_pretrained(
        args.model,
        tensor_parallel_size=args.tp,
        dtype=torch.bfloat16,
        max_requests=8,
        max_model_len=16384,
        max_num_batched_tokens=512,
        greedy=True,
        use_paged_kv=True,
        attention_backend="flash",
        compression=policy,
        cuda_graph=args.graph,
        gpu_memory_utilization=args.utilization,
        cache_budget_bytes=512 * 2**20 // args.tp if args.utilization is None else None,
    )
    try:
        report["cache"] = engine.cache_stats()
        if engine.cache_plan.capacity < len(prompts):
            raise ValueError("预算不足以同时容纳两条请求")
        meter = engine.executor.states.meter
        for _ in range(args.warmup):
            measure_workload(engine, prompts, 16)
            engine.completed.clear()
        for _ in range(args.repeat):
            meter.report()
            meter.publish_ms = meter.ms = meter.count = meter.removed = 0
            engine.executor.states.kv_pool.peak_blocks = 0
            before = engine.memory_stats(reset_peak=True)
            trial = measure_workload(engine, prompts, 16)
            after = engine.memory_stats()
            replays = [
                b["graph_replays"] - a["graph_replays"]
                for a, b in zip(before, after, strict=True)
            ]
            if replays != [15 if args.graph else 0] * args.tp:
                raise RuntimeError(f"各 rank 的 Decode 重放次数异常 {replays}")
            trial.update(before=before, after=after, rank0_meter=meter.report())
            if bool(meter.count) != args.compressed:
                raise RuntimeError("压缩触发状态异常")
            report["trials"].append(trial)
            engine.completed.clear()
        if policy:
            key = (
                "rank0_selection_extra_bytes"
                if args.compression_backend == "reference"
                else "rank0_compact_extra_bytes"
            )
            report[key] = profile_selection(engine, prompts)
        report["summary"] = {}
        for key in (
            "ttft_ms",
            "tpot_ms",
            "itl_ms",
            "prefill_processed_tokens_per_s",
            "decode_output_tokens_per_s",
            "output_tokens_per_s",
        ):
            values = [t["metrics"][key] for t in report["trials"]]
            report["summary"][key] = distribution(
                [v["mean"] if isinstance(v, dict) else v for v in values]
            )
    finally:
        engine.close()
    report["gpu_after"] = gpu_state()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(args.output, report["summary"]["tpot_ms"], flush=True)


if __name__ == "__main__":
    main()
