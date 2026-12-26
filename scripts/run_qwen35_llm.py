"""公共LLM入口演示：批量文本/图片输入及可选单机TP多卡。"""

import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3.5-0.8B-reference")
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["The capital of France is", "The capital of Japan is"],
    )
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        help="图文请求加入批次，同时保留--prompts中的纯文本请求",
    )
    parser.add_argument(
        "--image-question",
        default="What is the main color of this image? Answer briefly.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--attention-backend", choices=["reference", "flash"])
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("输出目录已存在")
    options = dict(
        device=args.device,
        dtype=getattr(torch, args.dtype),
        tensor_parallel_size=args.tensor_parallel_size,
        enable_multimodal=bool(args.image),
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        greedy=True,
    )
    if args.attention_backend:
        options["attention_backend"] = args.attention_backend
    prompts = list(args.prompts)
    if args.image:
        prompts.insert(
            0,
            [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": p} for p in args.image]
                    + [{"type": "text", "text": args.image_question}],
                }
            ],
        )
    with LLM(args.model, **options) as llm:
        params = SamplingParams(max_tokens=args.max_new_tokens)
        ids = [llm.add_request(prompt, params) for prompt in prompts]
        trace = []
        while not llm.is_finished():
            llm.step()
            trace.append(dict(llm.last_step))
        report = {
            "results": [llm.result(i, skip_special_tokens=True) for i in ids],
            "cache": llm.cache_stats(),
            "trace": trace,
            "dtype": args.dtype,
        }
        if args.output:
            args.output.mkdir(parents=True)
            (args.output / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n"
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
