"""Gated DeltaNet 的逐 token 数值参考，不依赖 FLA 或 Triton。"""

import torch


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6):
    # 保留官方参考路径的顺序：先在输入精度中做 L2 归一化，再转 FP32 递推。
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    normalize_qk: bool = True,
    output_final_state: bool = True,
    lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Q/K=[B,T,H,Dk]，V=[B,T,H,Dv]，g/beta=[B,T,H]。

    各头已经对齐；若V头多于K头，应由上层先扩展Q/K。
    g是对数衰减（通常非正），beta是已经过sigmoid的更新强度。
    状态为FP32的 [B,H,Dk,Dv]，输出恢复到Q的输入精度。
    """
    if query.ndim != 4 or query.shape != key.shape or value.ndim != 4:
        raise ValueError("Q/K应同为[B,T,H,Dk]，V应为[B,T,H,Dv]")
    batch, length, heads, key_dim = key.shape
    if min(batch, length, heads, key_dim) <= 0 or value.shape[:3] != key.shape[:3] or value.size(-1) <= 0:
        raise ValueError("需要非空Q/K/V，且batch、token数和头数一致")
    if g.shape != key.shape[:3] or beta.shape != key.shape[:3]:
        raise ValueError("g和beta的形状应为[B,T,H]")
    if any(tensor.device != query.device for tensor in (key, value, g, beta)):
        raise ValueError("Q/K/V/g/beta必须位于同一设备")
    value_dim = value.size(-1)
    if initial_state is not None:
        if initial_state.shape != (batch, heads, key_dim, value_dim):
            raise ValueError("循环状态应为[B,H,Dk,Dv]")
        if initial_state.dtype != torch.float32 or initial_state.device != query.device:
            raise ValueError("循环状态必须为同设备的FP32张量")
    input_dtype = query.dtype
    if normalize_qk:
        query, key = _l2_normalize(query), _l2_normalize(key)
    query, key, value, g, beta = (
        tensor.transpose(1, 2).contiguous().float() for tensor in (query, key, value, g, beta)
    )
    query = query * (1 / (key_dim ** 0.5))
    state = (torch.zeros((batch, heads, key_dim, value_dim), device=query.device, dtype=torch.float32)
             if initial_state is None else initial_state)
    output = torch.empty((batch, heads, length, value_dim), device=query.device, dtype=torch.float32)
    for i in range(length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        decay = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        strength = beta[:, :, i].unsqueeze(-1)
        # ① 衰减旧记忆。
        previous = state
        state = state * decay
        # ② 当前K从旧记忆读出的V预测，和实际V比较得到修正量。
        prediction = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        correction = (v_t - prediction) * strength
        # ③ 通过外积更新记忆；不原地修改调用者的initial_state。
        state = state + k_t.unsqueeze(-1) * correction.unsqueeze(-2)
        if lengths is not None:
            state = torch.where((i < lengths)[:, None, None, None], state, previous)
        # ④ 用当前Q读取已经更新的状态。
        output[:, :, i] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return output.transpose(1, 2).contiguous().to(input_dtype), state if output_final_state else None
