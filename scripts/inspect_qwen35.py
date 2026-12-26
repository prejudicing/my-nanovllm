"""第一步：直接检查 Qwen3.5 JSON 配置，不依赖 Transformers 或 GPU。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def summarize(config: dict, block_size: int = 256) -> dict:
    # 完整多模态检查点有 text_config；独立文本配置直接使用顶层字段。
    text = config.get("text_config", config)
    if text.get("model_type") != "qwen3_5_text":
        raise ValueError("需要 Qwen3.5 稠密模型的 text_config（qwen3_5_text）")
    layer_types = text["layer_types"]
    if len(layer_types) != text["num_hidden_layers"]:
        raise ValueError("layer_types 长度与 num_hidden_layers 不一致")
    counts = Counter(layer_types)
    if counts.keys() - {"linear_attention", "full_attention"}:
        raise ValueError("发现尚不支持的层类型")
    if block_size <= 0 or block_size % 256:
        raise ValueError("当前引擎要求 block_size 是正的 256 倍数")

    dtype = text.get("dtype", text.get("torch_dtype"))
    element_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}.get(dtype)
    if element_bytes is None:
        raise ValueError(f"暂不估算此 dtype 的缓存大小：{dtype}")
    # 仅计单 GPU、Full Attention 的 K+V；不包含循环状态和卷积状态。
    per_layer_block = (
        2 * block_size * text["num_key_value_heads"]
        * text["head_dim"] * element_bytes
    )
    return {
        "model_type": config["model_type"],
        "has_vision_config": "vision_config" in config,
        "hidden_size": text["hidden_size"],
        "intermediate_size": text["intermediate_size"],
        "dtype": dtype,
        "num_hidden_layers": len(layer_types),
        "layer_counts": dict(counts),
        "layers": [{"layer_id": i, "type": kind} for i, kind in enumerate(layer_types)],
        "full_attention": {
            key: text[key] for key in (
                "num_attention_heads", "num_key_value_heads", "head_dim", "attn_output_gate"
            )
        },
        "linear_attention": {
            key: text[key] for key in (
                "linear_num_key_heads", "linear_num_value_heads",
                "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim"
            )
        },
        "rope_parameters": text["rope_parameters"],
        "kv_cache_estimate": {
            "scope": "单GPU，仅Full Attention KV，不含循环/卷积状态、权重或临时空间",
            "block_size_tokens": block_size,
            "per_full_attention_layer_block_bytes": per_layer_block,
            "all_full_attention_layers_block_bytes": per_layer_block * counts["full_attention"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="本地 config.json 路径")
    parser.add_argument("--download-config", action="store_true", help="下载官方0.8B配置到指定路径，不下载权重")
    parser.add_argument("--revision", default="main", help="HF修订名或commit；可指定commit复现")
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args()
    try:
        if args.download_config:
            if args.config.exists():
                raise ValueError("目标文件已存在；请直接读取或选择新路径")
            url = f"https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/{args.revision}/config.json"
            with urlopen(url, timeout=60) as response:
                raw = response.read()
            # 验证成功后才保存，避免将错误响应留作配置。
            summarize(json.loads(raw), args.block_size)
            args.config.parent.mkdir(parents=True, exist_ok=True)
            args.config.write_bytes(raw)
        else:
            raw = args.config.read_bytes()
        result = summarize(json.loads(raw), args.block_size)
        result["config_sha256"] = hashlib.sha256(raw).hexdigest()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, URLError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"配置检查失败：{exc}\n")


if __name__ == "__main__":
    main()
