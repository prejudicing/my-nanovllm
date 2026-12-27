"""官方 vLLM 0.36.0 的同步离线入口。只在官方环境导入 vLLM。"""

import time


def official(model, folder, save, execute, probe):
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.llm_engine import LLMEngine

    if vllm.__version__ != "0.36.0":
        raise RuntimeError("本次调度器观测适配 vLLM 0.36.0")
    args = EngineArgs(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_model_len=16384 if probe else 33792,
        max_num_seqs=512 if probe else 64,
        max_num_batched_tokens=32768 if probe else 4096,
        gpu_memory_utilization=0.70,
        enable_prefix_caching=False,
        language_model_only=True,
        skip_tokenizer_init=True,
        enable_chunked_prefill=True,
        async_scheduling=False,
        disable_log_stats=True,
        seed=42,
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64]
            + ([128, 192, 256, 320, 384, 448, 512] if probe else []),
        ),
    )
    engine = LLMEngine.from_engine_args(args)
    try:
        scheduler = engine.engine_core.engine_core.scheduler
        kv = scheduler.kv_cache_manager
        config = kv.kv_cache_config
        managers = kv.coordinator.single_type_managers
        groups = [
            dict(
                manager=type(manager).__name__,
                layers=group.layer_names,
                block_size=group.block_size,
                page_bytes=group.page_size_bytes,
            )
            for group, manager in zip(config.kv_cache_groups, managers, strict=True)
        ]
        free = kv.block_pool.get_num_free_blocks
        idle = free()
        save(
            folder / "config.json",
            dict(
                version=vllm.__version__,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                groups=groups,
                idle=idle,
                num_blocks=config.num_blocks,
                stages=[s.bytes_per_block for s in config.pipeline_stages],
                config=str(engine.vllm_config),
            ),
        )
        # 在分配后、结束回收前计数。禁用前缀复用，无跨请求共享历史页。
        schedule = scheduler.schedule
        stats = {}

        def observed(*a, **kw):
            plan = schedule(*a, **kw)
            stats["preemptions"] += len(plan.preempted_req_ids or ())
            stats["peak_active"] = max(stats["peak_active"], len(scheduler.running))
            used = idle - free()
            if used > stats["blocks"]:
                stats["blocks"] = used
                stats["group_blocks"] = [
                    sum(map(len, m.req_to_blocks.values())) for m in managers
                ]
            return plan

        scheduler.schedule = observed
        seq = 0

        def run(prompts, tokens):
            nonlocal seq
            stats.update(preemptions=0, peak_active=0, blocks=0, group_blocks=[])
            params = SamplingParams(
                temperature=0.0,
                max_tokens=tokens,
                ignore_eos=True,
                detokenize=False,
                output_kind=RequestOutputKind.DELTA,
            )
            requests = [
                dict(index=i, prompt_tokens=len(p), token_ids=[], token_times_s=[])
                for i, p in enumerate(prompts)
            ]
            offset = seq
            start = time.perf_counter()
            for prompt in prompts:
                engine.add_request(str(seq), {"prompt_token_ids": prompt}, params)
                seq += 1
            while engine.has_unfinished_requests():
                outputs = engine.step()
                elapsed = time.perf_counter() - start
                for output in outputs:
                    r = requests[int(output.request_id) - offset]
                    delta = output.outputs[0].token_ids
                    if len(delta) > 1:
                        raise RuntimeError("单步出现多个输出，无法对齐时间戳")
                    r["token_ids"].extend(delta)
                    r["token_times_s"].extend([elapsed] * len(delta))
            if any(len(r["token_ids"]) != tokens for r in requests) or free() != idle:
                raise RuntimeError("输出长度或缓存回收异常")
            return dict(requests=requests, seconds=elapsed, **stats)

        if not probe:
            execute(folder, run)
            return
        # 先用单条请求估算容量，再实际运行临界负载和相邻点。
        single = run([[17, 392, 828, 72] * 2048], 128)
        save(folder / "single.json", single)
        n = min(512, idle // single["blocks"])
        low, high = 0, 513
        while high - low > 1:
            if probe(folder, run, n):
                low = n
                n = min(n + 1, 512) if high == 513 else (low + high) // 2
            else:
                high = n
                n = (
                    n - 1
                    if not low and high == min(512, idle // single["blocks"])
                    else (low + high) // 2
                )
        save(
            folder / "bound.json",
            dict(verified=low, failed=high if high <= 512 else None),
        )
    finally:
        engine.engine_core.shutdown()
