"""运行自实现的Qwen3.5纯文本参考模型，尚不使用nano-vllm调度器。"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.models.qwen35 import Qwen35ForCausalLM


@torch.inference_mode()
def run(args):
    if args.output is not None and args.output.exists():
        raise ValueError("输出目录已存在，请使用新路径")
    if not torch.cuda.is_available():
        raise ValueError("真实模型示例需要CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config_json = json.loads((args.model / "config.json").read_text())
    config = SimpleNamespace(**config_json.get("text_config", config_json))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tokenizer(args.prompt, return_tensors="pt").input_ids.cuda()
    if ids.size(1) > args.max_input_tokens:
        raise ValueError("输入超过本参考示例的长度限制；当前实现显式生成注意力矩阵")
    if ids.size(1) + args.max_new_tokens - 1 > config.max_position_embeddings:
        raise ValueError("输入加生成长度超过模型位置上限")
    model = Qwen35ForCausalLM(config, device="cuda", dtype=getattr(torch, args.dtype)).eval()
    loading = model.load_weights(args.model)
    print(f"文本权重加载完成：{loading}", flush=True)
    result = model(ids)
    generated = []
    eos = config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    for i in range(args.max_new_tokens):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        token_id = token.item()
        generated.append(token_id)
        if token_id in eos_ids or i + 1 == args.max_new_tokens:
            break
        result = model(token, state=result.state)
    report = {
        "model": str(args.model.resolve()), "dtype": args.dtype,
        "precision_policy": "A_log、门控Norm、循环状态保留FP32；其他参数使用所选dtype",
        "input_ids": ids[0].tolist(), "generated_ids": generated,
        "completion": tokenizer.decode(generated, skip_special_tokens=True),
        "loading": loading, "gpu": torch.cuda.get_device_name(),
        "notes": "单卡、无padding参考模型；未接入分页缓存、调度、CUDA Graph或多模态",
    }
    if args.output is not None:
        args.output.mkdir(parents=True)
        (args.output / "generation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3.5-0.8B-reference"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-input-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.max_new_tokens, args.max_input_tokens) <= 0:
        parser.error("输入和生成长度上限必须为正数")
    run(args)


if __name__ == "__main__":
    main()
