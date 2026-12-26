"""从本地真实文本权重生成 E4M3 分块检查点，独立反量化后核对 TP 分片。"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.qwen35_tp import shard_model
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.models.qwen35_fp8 import load_fp8
from nanovllm.sampling_params import SamplingParams


def convert(source, dest):
    # 保留词嵌入、卷积和归一化精度。仅生成文本检查点，没有量化视觉和 MTP 权重。
    dest.mkdir(parents=True)
    cfg = json.loads((source / "config.json").read_text())["text_config"]
    cfg["quantization_config"] = dict(quant_method="fp8", weight_block_size=[128, 128])
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
    ):
        if (source / name).exists():
            shutil.copyfile(source / name, dest / name)
    for file in sorted(source.glob("*.safetensors")):
        tensors = {}
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if (
                    not key.startswith("model.language_model.")
                    and key != "lm_head.weight"
                ):
                    continue
                w = f.get_tensor(key)
                if w.ndim == 2 and ".layers." in key and key.endswith(".weight"):
                    m, n = w.shape
                    padded = torch.nn.functional.pad(
                        w.float(), (0, -n % 128, 0, -m % 128)
                    )
                    blocks = padded.reshape(padded.shape[0] // 128, 128, -1, 128)
                    scale = blocks.abs().amax((1, 3)).clamp_min(1e-12) / 448
                    quant = (blocks / scale[:, None, :, None]).clamp(-448, 448)
                    w = (
                        quant.reshape_as(padded)[:m, :n]
                        .to(torch.float8_e4m3fn)
                        .contiguous()
                    )
                    tensors[key + "_scale_inv"] = scale
                tensors[key] = w
            if tensors:
                save_file(tensors, dest / file.name)


@torch.no_grad()
def compare(path):
    cfg = SimpleNamespace(**json.loads((path / "config.json").read_text()))

    def model():
        return Qwen35ForCausalLM(cfg, device="cpu", dtype=torch.bfloat16).eval()

    full = model()
    params = dict(full.named_parameters())
    loaded = set()
    for file in path.glob("*.safetensors"):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith("_scale_inv"):
                    continue
                w = f.get_tensor(key)
                if w.dtype == torch.float8_e4m3fn:
                    # 独立对照先展开整个 scale，再切分模型，避免与加载器共享行列映射。
                    scale = (
                        f.get_tensor(key + "_scale_inv")
                        .repeat_interleave(128, 0)
                        .repeat_interleave(128, 1)
                    )
                    w = w.float() * scale[: w.shape[0], : w.shape[1]]
                name = key.replace("model.language_model.", "model.")
                if name == "lm_head.weight" and cfg.tie_word_embeddings:
                    name = "model.embed_tokens.weight"
                params[name].copy_(w)
                loaded.add(name)
    if loaded != params.keys():
        raise ValueError("对照模型权重不完整")
    from copy import deepcopy

    result = []
    for rank in range(2):
        expected = shard_model(deepcopy(full), rank, 2)
        local = shard_model(model(), rank, 2)
        times = []
        for _ in range(4):
            begin = perf_counter()
            info = load_fp8(local, path)
            times.append(perf_counter() - begin)
        if not info["fp8"]:
            raise AssertionError("没有 FP8 参数")
        torch.testing.assert_close(
            local.state_dict(), expected.state_dict(), atol=0, rtol=0
        )
        result.append(dict(rank=rank, **info, load_seconds=times))
        del expected, local
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--convert-from", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    if args.convert_from:
        convert(args.convert_from, args.checkpoint)
    report = dict(checkpoint=str(args.checkpoint), ranks=compare(args.checkpoint))
    if not args.cpu_only:
        prompts = [[760, 6511, 314, 9338, 369], [17, 392, 828, 72] * 3]
        outputs = []
        for tp in (1, 2):
            engine = Qwen35Engine.from_pretrained(
                args.checkpoint,
                tensor_parallel_size=tp,
                use_paged_kv=True,
                attention_backend="flash",
                max_requests=2,
                max_model_len=128,
                max_num_batched_tokens=8,
                greedy=True,
            )
            try:
                engine.memory_stats(reset_peak=True)
                out = engine.generate(
                    prompts, SamplingParams(max_tokens=8, ignore_eos=True)
                )
                outputs.append(
                    dict(
                        tp=tp,
                        ids=[r["token_ids"] for r in out],
                        memory=engine.memory_stats(),
                    )
                )
            finally:
                engine.close()
            del engine
        report["outputs"] = outputs
        report["tp_equal"] = outputs[0]["ids"] == outputs[1]["ids"]
    print(json.dumps(report, indent=2))
    if not report.get("tp_equal", True):
        raise SystemExit("FP8 分片加载后单卡与双卡输出不同")


if __name__ == "__main__":
    main()
