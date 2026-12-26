"""演示Qwen3.5批量请求调度、分块Prefill及状态自动释放。"""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.sampling_params import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3.5-0.8B-reference"))
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--prompts", nargs="+", default=["The capital of France is", "The capital of Japan is"])
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--prefill-budget", type=int, default=2)
    parser.add_argument("--max-requests", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--cache-budget-mib", type=int)
    parser.add_argument("--no-state-pool", action="store_true")
    parser.add_argument("--no-paged-kv", action="store_true", help="保留线性状态池，对照动态Full KV")
    parser.add_argument("--attention-backend", choices=["reference", "flash"], default="reference")
    parser.add_argument("--no-batching", action="store_true")
    parser.add_argument("--sample", action="store_true", help="使用温度采样，默认greedy便于验证")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("输出目录已存在，请指定新路径")
    if min(args.max_new_tokens, args.prefill_budget, args.max_requests, args.max_num_seqs, args.max_model_len) <= 0:
        parser.error("长度和容量参数必须为正数")
    if args.cache_budget_mib is not None and args.cache_budget_mib <= 0:
        parser.error("缓存预算必须为正数")
    if args.attention_backend == "flash" and (args.dtype != "bfloat16" or args.no_paged_kv or args.no_state_pool):
        parser.error("Flash后端需要BF16、分页KV和状态池")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = Qwen35Engine.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), max_requests=args.max_requests,
        max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.prefill_budget,
        max_model_len=args.max_model_len, greedy=not args.sample,
        use_state_pool=not args.no_state_pool,
        use_paged_kv=not (args.no_state_pool or args.no_paged_kv),
        attention_backend=args.attention_backend,
        batching=not args.no_batching,
        cache_budget_bytes=None if args.cache_budget_mib is None else args.cache_budget_mib * 2**20,
    )
    trace = []
    try:
        params = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens)
        ids = [engine.add_request(prompt, params) for prompt in args.prompts]
        while not engine.is_finished():
            engine.step()
            trace.append(dict(engine.last_step))
            if args.trace:
                print(json.dumps(engine.last_step, ensure_ascii=False), flush=True)
        report = {
            "results": [engine.result(seq_id) for seq_id in ids],
            "loading": engine.loading_report, "trace": trace,
            "remaining_state_slots": engine.executor.states.num_active,
            "dtype": args.dtype, "cache": engine.cache_stats(),
            "notes": "reference重建连续历史，flash直接读分页历史并与当前段合并；batching字段表示是否批量前向",
        }
        if args.output is not None:
            args.output.mkdir(parents=True)
            (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
