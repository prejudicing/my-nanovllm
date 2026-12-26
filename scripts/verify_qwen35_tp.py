"""用相同 token 对照 HF 基线，并在压缩提交边界注入故障。"""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.sampling_params import SamplingParams


def check_recovery(engine, prompt):
    """先记录无故障输出，再在相同分块边界重试和抢占。"""
    params = SamplingParams(max_tokens=5, ignore_eos=True)
    expected = engine.generate([prompt], params)[0]["token_ids"]
    seq = engine.add_request(prompt, params)
    engine.step()
    states = engine.executor.states
    old = states.get(seq)
    stats = engine.cache_stats()
    # rank 1 已提交临时页。让 rank 0 写入失败，迫使两端恢复旧映射。
    failure = RuntimeError("injected")
    if states.plan.compression.backend == "triton":
        fault = patch(
            "nanovllm.layers.qwen35_paged_compression.compact_batch",
            side_effect=failure,
        )
    else:
        fault = patch.object(states.kv_pool, "_write_suffix", side_effect=failure)
    with fault:
        try:
            engine.step()
        except RuntimeError as error:
            if str(error) != "injected":
                raise
        else:
            raise AssertionError("未触发写页故障")
    after = engine.cache_stats()
    if states.get(seq) is not old or any(
        after[k] != stats[k] for k in ("compressions", "kv_used_blocks", "active_slots")
    ):
        raise AssertionError("提交失败后状态未恢复")
    engine.step()
    state = states.get(seq)
    if (state.num_tokens, state.kv_length) != (12, 8):
        raise AssertionError("重试后逻辑长度或物理长度错误")
    while not engine.scheduler.running:
        engine.step()
    engine.step()
    if engine.last_step["phase"] != "decode" or not engine.preempt(seq):
        raise AssertionError("未在 Decode 后抢占")
    while not engine.is_finished():
        engine.step()
    actual = engine.result(seq)["token_ids"]
    stats = engine.cache_stats()
    if actual != expected or stats["active_slots"] or stats["kv_used_blocks"]:
        raise AssertionError((actual, expected, stats))
    return dict(token_ids=actual, compressions=stats["compressions"])


def check_page_reuse(engine):
    """三页池内先占两页，压缩到新页，核对下一请求复用的物理页号。"""
    params = SamplingParams(max_tokens=3, ignore_eos=True)
    pool = engine.executor.states.kv_pool
    seq = engine.add_request([42] * 384, params)
    engine.step()
    old = pool.block_table(seq)
    engine.step()
    new = pool.block_table(seq)
    state = engine.executor.states.get(seq)
    if (state.num_tokens, state.kv_length) != (384, 128):
        raise AssertionError("跨页压缩后长度错误")
    if (
        len(old) != 2
        or len(new) != 1
        or set(old) & set(new)
        or pool.num_used_blocks != 1
    ):
        raise AssertionError((old, new, pool.num_used_blocks))
    engine.cancel(seq)
    other = engine.add_request([43] * 320, params)
    engine.step()
    reused = pool.block_table(other)
    engine.cancel(other)
    if (
        set(reused) != set(old)
        or pool.num_used_blocks
        or engine.cache_stats()["active_slots"]
    ):
        raise AssertionError((old, reused))
    return dict(before=old, compact=new, reused=reused)


def check_reference(engine, ref):
    prompt = ref["input_ids"][0].tolist()
    expected = ref["generated_ids"][0, len(prompt) :].tolist()
    if len(expected) < 2:
        raise ValueError("参考输出须至少包含两个 token")
    seq = engine.add_request(
        prompt, SamplingParams(max_tokens=len(expected), ignore_eos=True)
    )
    # 只截取分块 Prefill 末尾及首轮 Decode 的词表输出。
    original = engine.executor._stage
    captured = []

    def observe(seqs, prefill):
        result = original(seqs, prefill)
        s = seqs[0]
        if (
            len(captured) < 2
            and s.num_cached_tokens + s.num_scheduled_tokens == s.num_tokens
        ):
            captured.append(result[0][0].detach().float().cpu())
        return result

    with patch.object(engine.executor, "_stage", observe):
        while not engine.is_finished():
            engine.step()
    actual = engine.result(seq)["token_ids"]
    metrics = {}
    for name, logits in zip(("prefill_logits", "decode_logits"), captured, strict=True):
        target = ref[name][0, -1].float()
        diff = (logits - target).abs()
        if not torch.isfinite(diff).all():
            raise AssertionError("logits 非有限")
        metrics[name] = dict(
            max_abs=diff.max().item(),
            mean_abs=diff.mean().item(),
            top1_equal=logits.argmax().item() == target.argmax().item(),
        )
    return dict(
        actual=actual,
        expected=expected,
        metrics=metrics,
        text=engine.result(seq)["text"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=Path("models/Qwen3.5-0.8B-reference")
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2), required=True)
    parser.add_argument("--backend", choices=("flash", "reference"), default="flash")
    parser.add_argument(
        "--compression-backend", choices=("reference", "triton"), default="reference"
    )
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    ref = load_file(args.reference / "reference.safetensors")
    options = dict(
        tensor_parallel_size=args.tp,
        cuda_graph=args.graph,
        greedy=True,
        max_requests=1,
        max_num_seqs=1,
        max_model_len=512,
        use_paged_kv=True,
        attention_backend=args.backend,
        dtype=torch.bfloat16,
    )
    report = dict(
        tp=args.tp,
        graph=args.graph,
        backend=args.backend,
        compression_backend=args.compression_backend,
    )
    for compressed in (False, True):
        engine = Qwen35Engine.from_pretrained(
            args.model,
            **options,
            max_num_batched_tokens=6 if compressed else 2,
            compression=dict(
                backend=args.compression_backend, keep=8, recent=4, interval=4
            )
            if compressed
            else None,
        )
        try:
            if compressed:
                prompt = (ref["input_ids"][0].tolist() * 17)[:17]
                report["recovery"] = check_recovery(engine, prompt)
            else:
                report["reference"] = check_reference(engine, ref)
            if args.graph:
                counts = [m["graph_replays"] for m in engine.memory_stats()]
                if len(counts) != args.tp or len(set(counts)) != 1 or not counts[0]:
                    raise AssertionError(f"各 rank Graph 重放异常 {counts}")
                report["recovery" if compressed else "reference"]["replays"] = counts
        finally:
            engine.close()
        del engine
    engine = Qwen35Engine.from_pretrained(
        args.model,
        **options,
        max_num_batched_tokens=320,
        compression=dict(
            backend=args.compression_backend, keep=128, recent=32, interval=256
        ),
    )
    try:
        report["pages"] = check_page_reuse(engine)
    finally:
        engine.close()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["reference"]["actual"] != report["reference"]["expected"]:
        raise SystemExit("贪心 token 与参考不同，请检查首个分歧位置")


if __name__ == "__main__":
    main()
