"""双卡独立进程对照。只观察外部任务，受干扰的轮次保留原始数据并判为无效。"""

import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def query(mode, keys):
    return (
        subprocess.check_output(
            ["nvidia-smi", f"--query-{mode}={keys}", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()
    )


def sample(directory, group=None):
    gpu = query(
        "gpu", "index,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm"
    )
    apps = query("compute-apps", "pid,gpu_bus_id,used_memory")
    foreign = []
    for line in apps:
        pid = int(line.split(",")[0])
        try:
            if os.getpgid(pid) != group:
                foreign.append(pid)
        except ProcessLookupError:
            # 两次查询间退出的进程无法归属，保守标记。
            foreign.append(pid)
    record = dict(
        time=datetime.datetime.now().astimezone().isoformat(),
        gpu=gpu,
        apps=apps,
        foreign=foreign,
        group=group,
    )
    with (directory / "check.jsonl").open("a") as stream:
        print(json.dumps(record), file=stream)
    if len(gpu) != 2:
        raise RuntimeError("该脚本面向恰好两张可见物理卡的机器")
    return not foreign and (
        group is not None or all(int(row.split(",")[2]) <= 2 for row in gpu)
    )


def validate(report, tp, mode):
    if report["cache"]["tensor_parallel_size"] != tp or len(report["trials"]) != 10:
        raise ValueError("TP 配置或测量轮数与预期不符")
    for trial in report["trials"]:
        requests = trial["requests"]
        if len(requests) != 2 or any(
            r["prompt_tokens"] != 8192 or len(r["token_ids"]) != 16 for r in requests
        ):
            raise ValueError("负载不完整")
        if trial["rank0_meter"]["compressions"] != (0 if mode == "base" else 10):
            raise ValueError("压缩次数异常")
        if trial["cache"]["kv_used_blocks"] or trial["cache"]["active_slots"]:
            raise ValueError("请求结束后缓存未清空")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    parser.add_argument(
        "--utilization", type=float, help="默认两卡合计 512 MiB 缓存预算"
    )
    parser.add_argument("--tp", type=int, choices=(1, 2), nargs="+", default=[2, 1])
    parser.add_argument(
        "--modes",
        choices=("base", "reference", "triton"),
        nargs="+",
        default=["base", "reference", "triton"],
    )
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if args.utilization is not None and not 0 < args.utilization < 1:
        parser.error("显存目标必须在 (0,1) 内")
    if len(set(args.tp)) != len(args.tp) or len(set(args.modes)) != len(args.modes):
        parser.error("测试组合不能重复")
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    end = time.monotonic() + 180
    start = None
    while time.monotonic() < end:
        if sample(directory):
            if start is None:
                start = time.monotonic()
            if time.monotonic() - start >= 15:
                break
        else:
            start = None
        time.sleep(1)
    else:
        sys.exit("未等到双卡连续空闲 15 秒")
    script = Path(__file__).with_name("profile_qwen35_memory.py")
    for mode in args.modes:
        for tp in args.tp:
            if not sample(directory):
                sys.exit("启动前检测到其他负载")
            out = directory / f"tp{tp}-{mode}.json"
            command = [
                sys.executable,
                str(script),
                "--model",
                args.model,
                "--tp",
                str(tp),
                "--warmup",
                "3",
                "--repeat",
                "10",
                "--output",
                str(out),
            ]
            if args.graph:
                command.append("--graph")
            if args.utilization is not None:
                command.extend(["--utilization", str(args.utilization)])
            if mode != "base":
                command.extend(["--compressed", "--compression-backend", mode])
            ok = True
            with subprocess.Popen(
                command,
                start_new_session=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", OMP_NUM_THREADS="2"),
            ) as proc:
                while proc.poll() is None:
                    if not sample(directory, proc.pid):
                        ok = False
                    time.sleep(0.5)
            if proc.returncode or not ok:
                sys.exit(f"{out} 执行失败或受到其他任务干扰，整组无效")
            validate(json.loads(out.read_text()), tp, mode)
            time.sleep(2)
    (directory / "complete").touch()


if __name__ == "__main__":
    main()
