"""同一目标模型、同一组输入，对照单请求贪心 MTP 与逐 token 执行。"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.utils.qwen35_benchmark import distribution


@torch.inference_mode()
def greedy(engine, ids, count):
    state = None
    result = []
    while len(result) < count:
        out = engine.model(torch.tensor([ids], device="cuda"), state=state)
        state = out.state
        token = out.logits[0, -1].argmax().item()
        result.append(token)
        if token in engine.scheduler.eos_token_ids:
            break
        ids = [token]
    return dict(token_ids=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    args = parser.parse_args()
    if args.repeat < 1 or args.tokens < 2:
        parser.error("至少重复一次且输出至少两个 token")
    e = Qwen35Engine.from_pretrained(
        args.model,
        greedy=True,
        dtype=getattr(torch, args.dtype),
        max_requests=1,
        max_model_len=512,
    )
    try:
        prompts = [
            "The capital of France is",
            "1, 2, 3, 4, 5,",
            "def fibonacci(n):\n",
            "Once upon a time in a small village",
            "中国的首都是",
            "The quick brown fox",
        ]
        inputs = [e.tokenizer.encode(p, add_special_tokens=False) for p in prompts]

        def mtp(engine, ids, count):
            return engine.generate_mtp(ids, count)

        methods = [greedy, mtp]
        report = dict(args=vars(args), prompts=prompts, trials=[])
        for fn in methods:
            fn(e, inputs[0], args.tokens)
            torch.cuda.synchronize()
            report[fn.__name__ + "_resident_bytes"] = torch.cuda.memory_allocated()
        for i in range(args.repeat):
            one = {}
            for fn in methods[:: 1 if i % 2 == 0 else -1]:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                outputs = [fn(e, ids, args.tokens) for ids in inputs]
                torch.cuda.synchronize()
                one[fn.__name__] = dict(
                    seconds=perf_counter() - start,
                    outputs=outputs,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
            one["matches"] = [
                a["token_ids"] == b["token_ids"]
                for a, b in zip(one["greedy"]["outputs"], one["mtp"]["outputs"])
            ]
            report["trials"].append(one)
        report["speedup"] = distribution(
            [x["greedy"]["seconds"] / x["mtp"]["seconds"] for x in report["trials"]]
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not all(all(trial["matches"]) for trial in report["trials"]):
            raise SystemExit("投机解码与逐 token 结果不一致")
    finally:
        e.close()


if __name__ == "__main__":
    main()
