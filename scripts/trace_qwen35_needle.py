"""单请求逐层追踪 Needle 原始位置。仅读取实际 Top-K 结果，不改变选择。"""

import argparse
import json
from pathlib import Path
import re
from unittest.mock import patch

import torch


def locate(ids, target):
    hits = [
        i
        for i in range(len(ids) - len(target) + 1)
        if ids[i : i + len(target)] == target
    ]
    if not target or len(hits) != 1:
        raise ValueError("密码需要在 token 序列中唯一匹配")
    return list(range(hits[0], hits[0] + len(target)))


class Trace:
    def __init__(self, positions):
        self.positions = positions
        self.history = None
        self.seen = 0
        self.events = []

    def record(self, indices, length, recent):
        # 各层各头选择不同，不能把第一个头的物理位置用于其他头。
        indices = indices.detach().cpu()
        shape = indices.shape[:2]
        if self.history is None:
            self.history = torch.empty((*shape, 0), dtype=torch.long)
        added = length - self.history.size(-1)
        if added <= 0 or self.history.shape[:2] != shape:
            raise ValueError("只支持单请求、无抢占的连续追踪")
        suffix = torch.arange(self.seen, self.seen + added).expand(*shape, -1)
        self.seen += added
        source = torch.cat((self.history, suffix), -1)
        self.history = torch.cat(
            (source.gather(-1, indices), source[:, :, -recent:]), -1
        )
        # -1 表示尚未读到，0 表示已被淘汰，1 表示当前页中仍保留。
        mask = torch.stack(
            [
                (self.history == p).any(-1).int()
                if p < self.seen
                else torch.full(shape, -1)
                for p in self.positions
            ],
            -1,
        )
        self.events.append(
            dict(
                logical_end=self.seen,
                retained=mask.tolist(),
                intact_heads=int((mask == 1).all(-1).sum()),
            )
        )


def summarize(report):
    """仅统计已经完整进入可筛选历史区的密码，排除未读入或受最近窗口保护的样本。"""
    rows = report["rows"]
    result = dict(samples=len(rows), score=sum(r["score"] for r in rows), events={})
    for row in rows:
        for event in row["events"]:
            end = event["logical_end"]
            if row["positions"][-1] >= end - report["policy"]["recent"]:
                continue
            stats = result["events"].setdefault(
                str(end),
                dict(heads_per_layer=0, intact={str(i): 0 for i in report["layers"]}),
            )
            stats["heads_per_layer"] += len(event["retained"][0])
            for index, heads in zip(report["layers"], event["retained"], strict=True):
                stats["intact"][str(index)] += sum(
                    all(v == 1 for v in head) for head in heads
                )
    return result


def main():
    from eval_qwen35_compression import Qwen35Engine, SamplingParams, tasks
    from nanovllm.engine.qwen35_compression import Compression

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--keep", type=int, default=3072)
    parser.add_argument("--pool-width", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--observation", type=int, default=1)
    parser.add_argument(
        "--layer-selection",
        choices=("independent", "max", "rank"),
        default="independent",
    )
    parser.add_argument(
        "--background-archive", help="从 LongBench 英文检索语料中选取自然背景"
    )
    parser.add_argument("--no-compression", action="store_true")
    parser.add_argument("--sink", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.samples < 1:
        parser.error("请用新输出路径和正样本数")
    args.longbench = None
    torch.set_num_threads(2)
    policy = Compression(
        args.keep,
        512,
        1024,
        args.pool_width,
        backend="triton",
        observation=args.observation,
        layer_selection=args.layer_selection,
        sink=args.sink,
    )
    e = Qwen35Engine.from_pretrained(
        args.model,
        greedy=True,
        attention_backend="flash",
        use_paged_kv=True,
        max_model_len=16384,
        max_requests=1,
        max_num_batched_tokens=512,
        compression=None if args.no_compression else policy,
    )
    try:
        report = dict(
            model=args.model,
            policy=None if args.no_compression else vars(policy),
            background_archive=args.background_archive,
            layers=list(e.cache_plan.layout.full_layers),
            rows=[],
        )
        original = Compression.best_indices

        def observe(self, scores, window=1, num_layers=1):
            best = original(self, scores, window, num_layers)
            trace.record(best, scores.size(-1), self.recent)
            return best

        for _, key, ids, answer in tasks(e.tokenizer, args, args.background_archive):
            trace = Trace(
                locate(ids, e.tokenizer.encode(answer, add_special_tokens=False))
            )
            with patch.object(Compression, "best_indices", observe):
                out = e.generate([ids], SamplingParams(max_tokens=16))[0]
            text = e.tokenizer.decode(out["token_ids"], skip_special_tokens=True)
            numbers = re.findall(r"\d+", text)
            row = dict(
                id=key,
                length=len(ids),
                expected=answer,
                text=text,
                score=numbers.count(answer) / max(1, len(numbers)),
                positions=trace.positions,
                events=trace.events,
            )
            report["rows"].append(row)
            print(
                key,
                text.strip(),
                row["score"],
                [x["intact_heads"] for x in trace.events],
                flush=True,
            )
        report["summary"] = summarize(report)
        print(report["summary"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            json.dump(report, f, ensure_ascii=False)
    finally:
        e.close()


if __name__ == "__main__":
    main()
