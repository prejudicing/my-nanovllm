"""第三步：用官方文本模型生成可复现的数值基线，不调用 nano-vllm 引擎。"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM


REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def error_metrics(actual, expected):
    difference = (actual.float() - expected.float()).abs()
    return {
        "max_abs": difference.max().item(),
        "mean_abs": difference.mean().item(),
        "argmax_equal": bool(torch.equal(actual.argmax(-1), expected.argmax(-1))),
    }


def snapshot_cache(cache, phase, tensors):
    # 转到 CPU 并 clone，避免后续 Decode 原地更新状态时改变此前快照。
    for kind in ("conv_states", "recurrent_states", "key_cache", "value_cache"):
        for layer, value in enumerate(getattr(cache, kind)):
            if value is not None:
                tensors[f"cache.{phase}.{kind}.{layer}"] = value.detach().cpu().clone().contiguous()


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise ValueError("输出目录已存在，请指定新目录以保留此前基线")
    if not torch.cuda.is_available():
        raise ValueError("此基线脚本需要 CUDA GPU")
    if args.download:
        snapshot_download(
            "Qwen/Qwen3.5-0.8B", revision=args.revision, local_dir=args.model,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.jinja", "merges.txt", "vocab.json"],
        )
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    text_config = config.get_text_config()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    # 完整检查点的文本前缀与纯文本类的模块层级不同，显式进行名称映射。
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        args.model,
        config=text_config,
        dtype=getattr(torch, args.dtype),
        attn_implementation="eager",
        local_files_only=True,
        key_mapping={r"^model\.language_model\.": "model."},
        output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"参考模型权重加载不完整：{loading}")
    unexpected = loading.get("unexpected_keys", [])
    if any(not name.startswith(("model.visual.", "mtp.")) for name in unexpected):
        raise ValueError(f"发现非视觉/MTP的未加载参数：{unexpected}")
    if args.preserve_linear_fp32:
        # 从源文件恢复原始F32参数，而非把已舍入的BF16值再升回F32。
        for file in sorted(args.model.glob("*.safetensors")):
            with safe_open(file, framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if name.startswith("model.language_model.") and name.endswith(("linear_attn.A_log", "linear_attn.norm.weight")):
                        target_name = name.replace("model.language_model.", "model.", 1)
                        module_name, parameter_name = target_name.rsplit(".", 1)
                        module = model.get_submodule(module_name)
                        module.register_parameter(parameter_name, torch.nn.Parameter(weights.get_tensor(name).float().clone()))
    model = model.eval().cuda()
    # 普通文本编码，不使用聊天模板，减少对模板及思考模式的依赖。
    encoded = tokenizer(args.prompt, return_tensors="pt")
    input_ids = encoded.input_ids.cuda()
    if input_ids.size(1) < 2:
        raise ValueError("基线输入至少需要两个 token，才能验证分块执行")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"文本模型加载完成，输入长度 {input_ids.size(1)}，开始记录基线", flush=True)

    prefill = model(input_ids, use_cache=True, output_hidden_states=True)
    tensors = {"input_ids": input_ids.cpu(), "prefill_logits": prefill.logits.float().cpu()}
    for i, hidden in enumerate(prefill.hidden_states):
        tensors[f"hidden_states.{i}"] = hidden.cpu().contiguous()
    snapshot_cache(prefill.past_key_values, "prefill", tensors)
    # hidden_states 的边界语义遵循 Transformers：嵌入输出、各层边界、最终归一化输出。
    next_token = prefill.logits[:, -1].argmax(-1, keepdim=True)
    decode = model(next_token, past_key_values=prefill.past_key_values, use_cache=True)
    snapshot_cache(decode.past_key_values, "decode", tensors)
    recompute = model(torch.cat([input_ids, next_token], dim=1), use_cache=False)
    tensors["decode_input_ids"] = next_token.cpu()
    tensors["decode_logits"] = decode.logits.float().cpu()
    tensors["recompute_last_logits"] = recompute.logits[:, -1:].float().cpu()

    # 从空状态逐 token 运行，检查循环状态、卷积状态与注意力缓存的连续更新。
    cache = None
    for i in range(input_ids.size(1)):
        step = model(input_ids[:, i:i + 1], past_key_values=cache, use_cache=True)
        cache = step.past_key_values
    tensors["tokenwise_last_logits"] = step.logits.float().cpu()

    # 从空状态分两段 prefill，验证下一段正确接续前一段状态。
    split = input_ids.size(1) // 2
    first = model(input_ids[:, :split], use_cache=True)
    second = model(input_ids[:, split:], past_key_values=first.past_key_values, use_cache=True)
    tensors["chunked_last_logits"] = second.logits[:, -1:].float().cpu()

    generated = model.generate(
        input_ids, max_new_tokens=args.max_new_tokens, do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    tensors["generated_ids"] = generated.cpu()
    if not all(torch.isfinite(t).all().item() for t in tensors.values()):
        raise ValueError("参考输出包含非有限数值，不保存为基线")
    metrics = {
        "decode_vs_recompute": error_metrics(decode.logits[:, -1:], recompute.logits[:, -1:]),
        "tokenwise_vs_prefill": error_metrics(step.logits[:, -1:], prefill.logits[:, -1:]),
        "chunked_vs_prefill": error_metrics(second.logits[:, -1:], prefill.logits[:, -1:]),
    }
    config_bytes = (args.model / "config.json").read_bytes()
    metadata = {
        "model": str(args.model.resolve()), "revision": args.revision,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "prompt": args.prompt, "input_ids": input_ids[0].tolist(),
        "dtype": args.dtype, "attention_backend": "eager",
        "seed": 0, "allow_tf32": False, "prompt_format": "plain_text",
        "preserve_linear_fp32": args.preserve_linear_fp32,
        "linear_attention_backends": {
            name: getattr(model.model.layers[0].linear_attn, name).__name__
            if getattr(model.model.layers[0].linear_attn, name) is not None else None
            for name in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule", "causal_conv1d_fn", "causal_conv1d_update")
        },
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "versions": {name: importlib.metadata.version(name) for name in (
            "transformers", "huggingface-hub", "tokenizers", "safetensors", "numpy"
        )},
        "hidden_state_shapes": [list(h.shape) for h in prefill.hidden_states],
        "loading_info": {key: sorted(value) if isinstance(value, set) else value for key, value in loading.items()},
        "metrics": metrics,
        "chunk_split": split,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "completion": tokenizer.decode(generated[0, input_ids.size(1):], skip_special_tokens=True),
        "notes": "短输入、单请求的官方参考；不代表性能基准或自实现已完成。revision由调用者记录，需使用对应修订的本地文件。",
        "comparison_notes": "记录原始误差，不自动判定通过。Transformers 5.3.0 的多token续段未接续旧循环状态，chunked_last_logits仅作诊断，不作为正确性目标。",
    }
    args.output.mkdir(parents=True)
    save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(args.output / "reference.safetensors"))
    (args.output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": metrics, "completion": metadata["completion"], "output": str(args.output)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3.5-0.8B-reference"))
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--download", action="store_true", help="先下载固定修订的官方0.8B检查点")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--preserve-linear-fp32", action="store_true", help="从检查点保留A_log和门控Norm的FP32精度，与自实现策略一致")
    parser.add_argument("--output", type=Path, default=Path("artifacts/qwen35-reference"))
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens 必须为正数")
    run(args)


if __name__ == "__main__":
    main()
