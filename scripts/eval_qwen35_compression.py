"""Matched BF16/Flash compression trials, retrieval and fixed-budget admission."""

import argparse
import hashlib
import json
import re
import zipfile
import gc
from pathlib import Path
import torch
from benchmark_qwen35 import Qwen35Engine, SamplingParams, measure_workload


def retrieval_rows(path):
    data = Path(path)
    if (
        hashlib.sha256(data.read_bytes()).hexdigest()
        != "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
    ):
        raise ValueError("Unexpected LongBench archive")
    with zipfile.ZipFile(data) as archive:
        rows = sorted(
            map(json.loads, archive.open("data/passage_retrieval_en.jsonl")),
            key=lambda r: r["length"],
        )
    return rows


def tasks(tokenizer, args, background_archive=None):
    def encode(prompt):
        return tokenizer.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=True,
            enable_thinking=False,
            add_generation_prompt=True,
            return_dict=False,
        )

    if background_archive:
        # 跳过上轮用作段落检索的前 32 条，保持密码和相对插入深度不变。
        backgrounds = retrieval_rows(background_archive)[32 : 32 + args.samples]
        if len(backgrounds) != args.samples:
            raise ValueError("自然背景样本不足")
    for i in range(args.samples):
        number = str(72519 + i * 127)
        background = "Clouds drift slowly across the valley. " * 750
        if background_archive:
            tokens = tokenizer.encode(
                backgrounds[i]["context"], add_special_tokens=False
            )[:6000]
            if len(tokens) < 6000:
                raise ValueError("自然背景不足 6000 tokens")
            split = len(tokens) * (i + 1) // (args.samples + 1)
            left, right = (
                tokenizer.decode(tokens[:split]),
                tokenizer.decode(tokens[split:]),
            )
        else:
            split = len(background) * (i + 1) // (args.samples + 1)
            left, right = background[:split], background[split:]
        prompt = (
            left
            + "\nThe secret vault code is "
            + number
            + ".\n"
            + right
            + "\nWhat is the secret vault code? Answer with just the number."
        )
        yield "needle", str(i), encode(prompt), number
    if args.longbench:
        rows = retrieval_rows(args.longbench)
        for row in rows[: args.samples]:
            prompt = (
                row["context"]
                + "\nWhich paragraph does this summary describe?\n"
                + row["input"]
                + "\nAnswer with only Paragraph and its number."
            )
            yield (
                "passage_retrieval_en",
                row["_id"],
                encode(prompt),
                row["answers"][0].split()[-1],
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    p.add_argument("--longbench")
    p.add_argument("--tp", type=int, choices=(1, 2), default=1)
    p.add_argument(
        "--compression-backend", choices=("reference", "triton"), default="reference"
    )
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--output", default="artifacts/compression-35.json")
    p.add_argument("--graph", action="store_true")
    p.add_argument(
        "--only",
        choices=("baseline", "compressed"),
        help="单独重跑指定配置，默认两组都执行",
    )
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--keep", type=int, default=1024)
    p.add_argument("--recent", type=int, default=256)
    p.add_argument("--observation", type=int, default=1)
    p.add_argument(
        "--layer-selection",
        choices=("independent", "max", "rank"),
        default="independent",
    )
    p.add_argument("--sink", type=int, default=0)
    p.add_argument("--pool-width", type=int, default=7)
    p.add_argument("--interval", type=int, default=512)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    result = dict(
        args=vars(args),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
    )
    path = Path(args.output)
    path.parent.mkdir(exist_ok=True, parents=True)

    def save():
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    for mode in [args.only] if args.only else ["baseline", "compressed"]:
        policy = (
            dict(
                keep=args.keep,
                observation=args.observation,
                layer_selection=args.layer_selection,
                sink=args.sink,
                backend=args.compression_backend,
                recent=args.recent,
                interval=args.interval,
                pool_width=args.pool_width,
            )
            if mode == "compressed"
            else None
        )
        e = Qwen35Engine.from_pretrained(
            args.model,
            device="cuda",
            tensor_parallel_size=args.tp,
            dtype=torch.bfloat16,
            greedy=True,
            attention_backend="flash",
            use_paged_kv=True,
            max_model_len=16384,
            max_requests=8,
            cache_budget_bytes=512 * 2**20 // args.tp,
            max_num_batched_tokens=512,
            compression=policy,
            cuda_graph=args.graph,
        )
        data = result[mode] = dict(cache=e.cache_stats(), trials=[], accuracy=[])
        meter = e.executor.states.meter

        def reset():
            meter.report()
            meter.publish_ms = meter.ms = meter.count = meter.removed = 0

        prompts = [
            ([17, 392, 828, 72] * ((args.length + 3) // 4))[: args.length]
            for _ in range(2)
        ]
        measure_workload(e, prompts, 3)
        for trial in range(args.trials):
            reset()
            e.executor.states.kv_pool.peak_blocks = 0
            torch.cuda.reset_peak_memory_stats()
            record = measure_workload(e, prompts, 16)
            record.update(
                meter.report(),
                peak_blocks_including_staging=e.executor.states.kv_pool.peak_blocks,
                peak_allocated=torch.cuda.max_memory_allocated(),
            )
            data["trials"].append(record)
            print(mode, record["metrics"], flush=True)
            save()
        # Verify the planner's slot ceiling by actually filling all slots.
        capacity = e.cache_plan.capacity
        probe = measure_workload(e, [prompts[0]] * capacity, 2)
        data["peak_active"] = max(
            x["active_state_slots_after_run"] for x in probe["steps"]
        )
        for kind, key, ids, answer in tasks(e.tokenizer, args):
            reset()
            out = e.generate([ids], SamplingParams(max_tokens=16))[0]
            text = e.tokenizer.decode(out["token_ids"], skip_special_tokens=True)
            numbers = re.findall(r"\d+", text)
            row = dict(
                compressions=meter.count,
                task=kind,
                id=key,
                length=len(ids),
                text=text,
                expected=answer,
                score=numbers.count(answer) / max(1, len(numbers)),
            )
            if policy and not meter.count:
                raise RuntimeError("检索样本未触发压缩，请延长输入或降低阈值")
            data["accuracy"].append(row)
            print(mode, row, flush=True)
            save()
        save()
        e.close()
        del e
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
