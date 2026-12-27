"""汇总双卡对照。输入是各环境下 compare_qwen35.py 生成的完成目录。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, quantiles


def timing(trial):
    # 两边都以最后一条请求首次出 token 为分界。排除混合步中已生成的 token。
    rows = trial["requests"]
    times = [r["token_times_s"] for r in rows]
    if any(
        len(t) < 2
        or t[0] <= 0
        or len(t) != len(r["token_ids"])
        or any(a >= b for a, b in zip(t, t[1:]))
        for t, r in zip(times, rows)
    ):
        raise ValueError("输出长度或时间戳异常")
    last = max(t[0] for t in times)
    finish = trial["seconds"]
    if not 0 < last < finish or max(t[-1] for t in times) > finish:
        raise ValueError("时间戳超出批次范围")
    intervals = [(b - a) * 1000 for t in times for a, b in zip(t, t[1:])]
    count = sum(len(t) for t in times)
    return dict(
        ttft_ms=mean(t[0] * 1000 for t in times),
        tpot_ms=mean(1000 * (t[-1] - t[0]) / (len(t) - 1) for t in times),
        itl_p95_ms=quantiles(intervals, n=100, method="inclusive")[94]
        if len(intervals) > 1
        else intervals[0],
        input_until_last_ttft_tokens_per_s=sum(r["prompt_tokens"] for r in rows) / last,
        decode_tail_tokens_per_s=sum(x > last for t in times for x in t)
        / (finish - last),
        output_tokens_per_s=count / finish,
        seconds=finish,
    )


def kv_mib(trial, config):
    # 官方混合池还包含 recurrent/conv。只按完整注意力组实际分配的页面求和。
    if "cache" in config:
        return trial["blocks"] * config["cache"]["kv_block_bytes"] * 2 / 2**20
    blocks = trial["group_blocks"]
    if sum(blocks) != trial["blocks"]:
        raise ValueError("组内页计数和共享池水位不一致")
    groups = list(zip(blocks, config["groups"], strict=True))
    if not any(g["manager"] == "FullAttentionManager" for _, g in groups):
        raise ValueError("未识别官方 Full Attention 页布局")
    return (
        2
        * sum(
            n * g["page_bytes"]
            for n, g in groups
            if g["manager"] == "FullAttentionManager"
        )
        / 2**20
    )


def monitor(d):
    mode = d.name
    if not (d / "complete").exists():
        raise ValueError(f"{mode} 尚未完成或监控未通过")
    samples = list(map(json.loads, (d / "check.jsonl").read_text().splitlines()))
    if any(s["foreign"] for s in samples if s["group"] is not None) or not any(
        s["group"] for s in samples
    ):
        raise ValueError("GPU 监控异常")
    return samples


def capacity_table(root):
    # 监控中的显存包含权重、图和临时空间，不能当作 KV 页字节数。
    rows = []
    for mode in ("official", "base", "triton"):
        folder = root / ("cap-" + mode)
        samples = monitor(folder)
        peak = max(
            int(gpu.split(",")[1]) for s in samples if s["group"] for gpu in s["gpu"]
        )
        if mode == "official":
            n = json.loads((folder / "bound.json").read_text())["verified"]
        else:
            n = json.loads((folder / "config.json").read_text())["cache"]["capacity"]
        trial = json.loads((folder / f"capacity-{n}.json").read_text())
        if (
            trial["full_steps"] < 15
            or trial.get("preemptions", 0)
            or trial["peak_active"] != n
            or len(trial["requests"]) != n
            or any(
                r["prompt_tokens"] != 8192 or len(r["token_ids"]) != 128
                for r in trial["requests"]
            )
        ):
            raise ValueError("容量验证未通过")
        rows.append([mode, n, trial["full_steps"], peak])
    with (root / "capacity.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "full_batch", "joint_steps", "sampled_peak_mib_per_gpu"])
        w.writerows(rows)


def summarize(root, modes):
    if __package__:
        from .compare_qwen35 import CASES, OUTPUT
    else:
        from compare_qwen35 import CASES, OUTPUT

    buf = []
    baseline = root / "official"
    short = json.loads((baseline / "short.json").read_text())["requests"][0][
        "token_ids"
    ]
    for mode in modes:
        d = root / mode
        monitor(d)
        cfg = json.loads((d / "config.json").read_text())
        actual = json.loads((d / "short.json").read_text())["requests"][0]["token_ids"]
        if len(short) != 16 or actual != short:
            raise ValueError(f"{mode} 短提示输出未与官方对齐")
        for length, n in CASES:
            trials = json.loads((d / f"{length}-{n}.json").read_text())
            if len(trials) != 5:
                raise ValueError("缺少正式测量轮次")
            values = []
            control = json.loads((baseline / f"{length}-{n}.json").read_text())
            for t, ref in zip(trials, control, strict=True):
                if len(t["requests"]) != n or any(
                    r["prompt_tokens"] != length or len(r["token_ids"]) != OUTPUT
                    for r in t["requests"]
                ):
                    raise ValueError("请求规模不匹配")
                values.append(
                    dict(
                        **timing(t),
                        kv_mib=kv_mib(t, cfg),
                        active=t["peak_active"],
                        tokens_equal_fraction=sum(
                            a == b
                            for r, u in zip(t["requests"], ref["requests"], strict=True)
                            for a, b in zip(r["token_ids"], u["token_ids"], strict=True)
                        )
                        / (n * OUTPUT),
                        preemptions=t.get("preemptions", 0),
                    )
                )
            for metric in values[0]:
                xs = [x[metric] for x in values]
                q = quantiles(xs, n=100, method="inclusive")
                buf.append([mode, length, n, metric, mean(xs), q[49], q[94]])
    with (root / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "length", "requests", "metric", "mean", "p50", "p95"])
        w.writerows(buf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    summarize(root, ["official", "base", "reference", "triton"])
    if (root / "cap-official").exists():
        capacity_table(root)
