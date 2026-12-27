"""4B 双卡离线对照。各引擎独立环境执行，逐请求保留时间戳和输出。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if __package__:
    from .benchmark_qwen35_dual import sample
else:
    from benchmark_qwen35_dual import sample

MODEL = "models/Qwen3.5-4B-reference"
CASES = [(n, 2) for n in (4096, 8192, 16384, 32768)] + [
    (8192, n) for n in (1, 8, 16, 32, 64)
]
OUTPUT = 128
PREFIX = [760, 6511, 314, 9338, 369]


def custom(mode, folder, capacity):
    import torch
    from benchmark_qwen35 import Qwen35Engine, measure_workload, source_fingerprint

    torch.manual_seed(42)
    policy = (
        None
        if mode == "base"
        else dict(backend=mode, keep=3072, recent=512, interval=1024)
    )
    engine = Qwen35Engine.from_pretrained(
        MODEL,
        tensor_parallel_size=2,
        greedy=True,
        dtype=torch.bfloat16,
        max_model_len=16384 if capacity else 33792,
        max_requests=512 if capacity else 64,
        max_num_seqs=512 if capacity else 64,
        max_num_batched_tokens=32768 if capacity else 4096,
        attention_backend="flash",
        use_paged_kv=True,
        compression=policy,
        cuda_graph=True,
        gpu_memory_utilization=0.70,
    )
    try:
        if engine.cache_plan.capacity < 64:
            raise RuntimeError("未能预留 64 条请求")
        save(
            folder / "config.json",
            dict(
                source=source_fingerprint(),
                torch=torch.__version__,
                cache=engine.cache_stats(),
            ),
        )

        def run(prompts, tokens):
            engine.executor.states.kv_pool.peak_blocks = 0
            start = engine.memory_stats(reset_peak=True)
            count = engine.cache_stats()["compressions"]
            trial = measure_workload(engine, prompts, tokens)
            end = engine.memory_stats()
            replays = [
                y["graph_replays"] - x["graph_replays"]
                for x, y in zip(start, end, strict=True)
            ]
            expected = max(0, len(prompts[0]) // 1024 - 3) if policy else 0
            c = trial["cache"]
            if (
                replays != [tokens - 1] * 2
                or c["compressions"] - count != expected * len(prompts)
                or trial["metrics"]["peak_active_state_slots"] != len(prompts)
            ):
                raise RuntimeError((replays, count, c))
            engine.completed.clear()
            return dict(
                requests=trial["requests"],
                seconds=trial["metrics"]["elapsed_s"],
                ranks=end,
                replays=replays,
                blocks=c["kv_peak_blocks_including_staging"],
                committed=trial["metrics"]["peak_kv_used_blocks"],
                peak_active=trial["metrics"]["peak_active_state_slots"],
            )

        if capacity:
            n = engine.cache_plan.capacity
            if n >= 512 or not probe(folder, run, n):
                raise RuntimeError("未验证完整规划容量")
        else:
            execute(folder, run)
    finally:
        engine.close()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f)


def execute(folder, run):
    save(folder / "short.json", run([PREFIX], 16))
    for length, n in CASES:
        prompts = [[17, 392, 828, 72] * (length // 4) for _ in range(n)]
        for _ in range(2):
            run(prompts, OUTPUT)
        trials = [run(prompts, OUTPUT) for _ in range(5)]
        save(folder / f"{length}-{n}.json", trials)
        print(
            folder.name, length, n, [round(t["seconds"], 3) for t in trials], flush=True
        )


def probe(folder, run, n):
    # 每步所有请求收到相同时间戳。去掉首 token 后取交集，连续覆盖才算满批。
    trial = run([[17, 392, 828, 72] * 2048 for _ in range(n)], OUTPUT)
    times = [r["token_times_s"] for r in trial["requests"]]
    shared = set.intersection(*(set(t[1:]) for t in times))
    longest = streak = 0
    for stamp in sorted({s for t in times for s in t}):
        streak = streak + 1 if stamp in shared else 0
        longest = max(longest, streak)
    trial["full_steps"] = longest
    save(folder / f"capacity-{n}.json", trial)
    print("capacity", n, longest, trial.get("preemptions", 0), flush=True)
    return longest >= 15 and not trial.get("preemptions", 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["base", "reference", "triton", "official"])
    p.add_argument("folder", type=Path)
    p.add_argument("--capacity", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    folder = args.folder
    if args.worker:
        if args.mode == "official":
            from qwen35_official import official

            official(MODEL, folder, save, execute, probe if args.capacity else None)
        else:
            custom(args.mode, folder, args.capacity)
        return
    folder.mkdir(parents=True)
    # 与已有双卡基准相同，检测到外部计算任务时保留现场，不写完成标志。
    # 上一组进程退出后，利用率可能还反映上一采样周期。必须重新连续空闲 15 秒。
    deadline = time.monotonic() + 180
    idle_since = None
    while time.monotonic() < deadline:
        if not sample(folder):
            idle_since = None
        elif idle_since is None:
            idle_since = time.monotonic()
        elif time.monotonic() - idle_since >= 15:
            break
        time.sleep(1)
    else:
        raise RuntimeError("启动前未等到双卡连续空闲 15 秒")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0,1",
        OMP_NUM_THREADS="2",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    proc = subprocess.Popen(
        [sys.executable, __file__, args.mode, str(folder), "--worker"]
        + (["--capacity"] if args.capacity else []),
        env=env,
        start_new_session=True,
    )
    valid = True
    while proc.poll() is None:
        if not sample(folder, proc.pid):
            valid = False
        time.sleep(0.5)
    if proc.returncode or not valid:
        raise RuntimeError(f"执行失败或发现外部 GPU 进程 {proc.returncode=} {valid=}")
    (folder / "complete").touch()


if __name__ == "__main__":
    main()
