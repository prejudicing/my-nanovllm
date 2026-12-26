"""基准指标的纯Python计算；时间统一使用相对工作负载开始时的秒数。"""

from statistics import mean


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}

    def percentile(q):
        position = (len(values) - 1) * q
        low = int(position)
        high = min(low + 1, len(values) - 1)
        return values[low] + (values[high] - values[low]) * (position - low)

    return {"count": len(values), "mean": mean(values), "p50": percentile(.5),
            "p95": percentile(.95), "min": values[0], "max": values[-1]}


def summarize_trial(requests, steps, elapsed_s):
    if elapsed_s <= 0 or not requests:
        raise ValueError("基准需要非空请求和正的总耗时")
    ttft, tpot, itl = [], [], []
    for request in requests:
        times = request["token_times_s"]
        if not times or len(times) != len(request["token_ids"]):
            raise ValueError("token时间戳数量与生成结果不符")
        if any(t < 0 or t > elapsed_s for t in times) or any(b < a for a, b in zip(times, times[1:])):
            raise ValueError("token时间戳必须单调且位于测量区间内")
        ttft.append(times[0] * 1000)
        intervals = [(b - a) * 1000 for a, b in zip(times, times[1:])]
        itl.extend(intervals)
        if intervals:
            tpot.append((times[-1] - times[0]) * 1000 / (len(times) - 1))
    prefill = [step for step in steps if step["phase"] == "prefill"]
    decode = [step for step in steps if step["phase"] == "decode"]

    def rate(items, key):
        seconds = sum(s["duration_s"] for s in items)
        return sum(s[key] for s in items) / seconds if seconds > 0 else None

    return {
        "elapsed_s": elapsed_s,
        "num_requests": len(requests),
        "generated_tokens": sum(len(r["token_ids"]) for r in requests),
        "ttft_ms": distribution(ttft), "tpot_ms": distribution(tpot), "itl_ms": distribution(itl),
        "output_tokens_per_s": sum(len(r["token_ids"]) for r in requests) / elapsed_s,
        "prefill_processed_tokens_per_s": rate(prefill, "scheduled_tokens"),
        "decode_output_tokens_per_s": rate(decode, "emitted_tokens"),
        "prefill_step_ms": distribution([s["duration_s"] * 1000 for s in prefill]),
        "decode_step_ms": distribution([s["duration_s"] * 1000 for s in decode]),
        "peak_kv_used_blocks": max((s["kv_used_blocks_after_run"] for s in steps), default=0),
        "peak_active_state_slots": max((s["active_state_slots_after_run"] for s in steps), default=0),
    }


def summarize_trials(trials):
    """每个trial作为一个样本，避免把同一轮请求误当成独立重复实验。"""
    result = {}
    for backend in dict.fromkeys(t["backend"] for t in trials):
        selected = [t for t in trials if t["backend"] == backend]
        first = [r["token_ids"] for r in selected[0]["requests"]]
        entry = {"trials": len(selected),
                 "outputs_stable_across_trials": all([r["token_ids"] for r in t["requests"]] == first for t in selected)}
        for key in ("elapsed_s", "output_tokens_per_s", "prefill_processed_tokens_per_s", "decode_output_tokens_per_s"):
            entry[key] = distribution([t["metrics"][key] for t in selected if t["metrics"][key] is not None])
        for key in ("ttft_ms", "tpot_ms", "itl_ms"):
            entry[f"{key}_mean_per_trial"] = distribution(
                [t["metrics"][key]["mean"] for t in selected if t["metrics"][key]["mean"] is not None])
        for key in ("peak_allocated_bytes", "peak_extra_allocated_bytes", "peak_reserved_bytes"):
            entry[key] = distribution([t["memory"][key] for t in selected if t["memory"][key] is not None])
        result[backend] = entry
    pairs = []
    for repeat in sorted({t["repeat"] for t in trials}):
        by_backend = {t["backend"]: t for t in trials if t["repeat"] == repeat}
        if "reference" in by_backend and "flash" in by_backend:
            reference, flash = by_backend["reference"], by_backend["flash"]
            pairs.append({
                "repeat": repeat,
                "outputs_match": [r["token_ids"] for r in reference["requests"]] == [r["token_ids"] for r in flash["requests"]],
                "output_throughput_ratio_flash_over_reference": flash["metrics"]["output_tokens_per_s"] / reference["metrics"]["output_tokens_per_s"],
            })
    return {"backends": result, "paired_comparisons": pairs}
