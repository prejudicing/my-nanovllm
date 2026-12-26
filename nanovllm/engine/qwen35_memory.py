"""Qwen3.5 初始化时的显存预算与显式诊断，不在逐 token 路径同步。"""

import torch
import torch.distributed as dist


def cache_budget(snapshots, utilization):
    """整卡目标占用减去已用显存。TP 各 rank 必须能容纳相同数量的请求。"""
    if type(utilization) not in (float, int) or not 0 < utilization < 1:
        raise ValueError("gpu_memory_utilization 必须在 (0, 1) 内")
    budgets = [int(total * utilization) - (total - free) for free, total in snapshots]
    if min(budgets) <= 0:
        raise ValueError(f"GPU 已用显存超出目标，逐卡剩余预算（字节）为 {budgets}")
    return min(budgets)


def plan_gpu_memory(model, utilization):
    device = model.model.embed_tokens.weight.device
    if device.type != "cuda":
        raise ValueError("gpu_memory_utilization 需要 CUDA")
    size = getattr(model, "tp_size", 1)
    if size > 1:
        if dist.get_backend() != "nccl" or dist.get_world_size() != size:
            raise ValueError("自动显存规划需要匹配的 NCCL 进程组")
        # 首次集合通信会初始化 NCCL。先建立通信缓冲，再采样可用显存。
        local = torch.zeros(2, dtype=torch.int64, device=device)
        gathered = torch.empty((size, 2), dtype=torch.int64, device=device)
        dist.all_reduce(local)
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    snapshots = [[free, total]]
    if size > 1:
        local.copy_(torch.tensor([free, total], dtype=torch.int64))
        dist.all_gather_into_tensor(gathered, local)
        snapshots = gathered.tolist()
    return cache_budget(snapshots, utilization), snapshots


def memory_snapshot(engine, reset_peak):
    device = engine.model.model.embed_tokens.weight.device
    if device.type != "cuda":
        raise ValueError("显存诊断需要 CUDA")
    torch.cuda.synchronize(device)
    if reset_peak:
        torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    # parameters() 对共享的 Embedding / LM Head 去重。
    weights = sum(
        p.numel() * p.element_size()
        for module in (engine.model, engine.vision_model)
        if module is not None
        for p in module.parameters()
    )
    stats = engine.cache_stats()
    return dict(
        device=str(device),
        graph_replays=stats["graph_replays"],
        free_bytes=free,
        total_bytes=total,
        weight_bytes=weights,
        linear_pool_bytes=stats["allocated_linear_pool_bytes"],
        kv_pool_bytes=stats["allocated_kv_pool_bytes"],
        allocated_bytes=torch.cuda.memory_allocated(device),
        reserved_bytes=torch.cuda.memory_reserved(device),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )
