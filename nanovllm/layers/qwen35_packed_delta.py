"""无padding的变长DeltaNet：共享投影，CUDA卷积/递推按序列边界执行。"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from nanovllm.layers.qwen35_delta import _l2_normalize, gated_delta_rule
from nanovllm.layers.qwen35_linear_attention import Qwen35DeltaState


@triton.jit
def _conv_tokens(
    X, W, S, CU, OWNER, Y, C: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
):
    token = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    seq = tl.load(OWNER + token)
    begin = tl.load(CU + seq)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in range(K):
        rel = token - begin - K + 1 + j
        previous = tl.load(
            S + (seq * C + channels) * K + K + rel,
            mask=(channels < C) & (rel < 0),
            other=0,
        ).to(tl.float32)
        current = tl.load(
            X + (begin + rel) * C + channels, mask=(channels < C) & (rel >= 0), other=0
        ).to(tl.float32)
        weight = tl.load(W + channels * K + j, mask=channels < C, other=0).to(
            tl.float32
        )
        acc += tl.where(rel >= 0, current, previous) * weight
    # torch Conv输出先舍入到输入精度，随后SiLU。
    acc = acc.to(X.dtype.element_ty).to(tl.float32)
    output = acc * tl.sigmoid(acc)
    tl.store(Y + token * C + channels, output, mask=channels < C)


@triton.jit
def _conv_state(X, S, CU, NEW, C: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    seq = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    begin = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    for j in range(K):
        rel = end - begin - K + j
        old = tl.load(
            S + (seq * C + channels) * K + K + rel,
            mask=(channels < C) & (rel < 0),
            other=0,
        )
        new = tl.load(
            X + (begin + rel) * C + channels, mask=(channels < C) & (rel >= 0), other=0
        )
        tl.store(
            NEW + (seq * C + channels) * K + j,
            tl.where(rel >= 0, new, old),
            mask=channels < C,
        )


@triton.jit
def _delta_state(
    Q,
    K,
    V,
    G,
    BETA,
    S,
    CU,
    O,
    FINAL,
    H: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    ik = tl.arange(0, BK)
    iv = tl.arange(0, BV)
    offsets = ((seq * H + head) * DK + ik[:, None]) * DV + iv[None, :]
    state = tl.load(S + offsets, mask=(ik[:, None] < DK) & (iv[None, :] < DV), other=0)
    begin = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    for token in range(begin, end):
        q = (
            tl.load(Q + (token * H + head) * DK + ik, mask=ik < DK, other=0).to(
                tl.float32
            )
            * SCALE
        )
        k = tl.load(K + (token * H + head) * DK + ik, mask=ik < DK, other=0).to(
            tl.float32
        )
        v = tl.load(V + (token * H + head) * DV + iv, mask=iv < DV, other=0).to(
            tl.float32
        )
        g = tl.load(G + token * H + head)
        beta = tl.load(BETA + token * H + head).to(tl.float32)
        state = state * tl.exp(g)
        prediction = tl.sum(state * k[:, None], axis=0)
        correction = (v - prediction) * beta
        state = state + k[:, None] * correction[None, :]
        output = tl.sum(state * q[:, None], axis=0)
        tl.store(O + (token * H + head) * DV + iv, output, mask=iv < DV)
    tl.store(FINAL + offsets, state, mask=(ik[:, None] < DK) & (iv[None, :] < DV))


def packed_recurrence(q, k, v, g, beta, initial, cu, lengths):
    if q.device.type == "cuda":
        q, k = _l2_normalize(q).contiguous(), _l2_normalize(k).contiguous()
        v, g, beta = v.contiguous(), g.contiguous(), beta.contiguous()
        output = torch.empty_like(v)
        final = torch.empty_like(initial)
        dk, dv = q.shape[-1], v.shape[-1]
        _delta_state[(len(lengths), v.shape[1])](
            q,
            k,
            v,
            g,
            beta,
            initial,
            cu,
            output,
            final,
            v.shape[1],
            dk,
            dv,
            triton.next_power_of_2(dk),
            triton.next_power_of_2(dv),
            dk**-0.5,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return output, final
    outputs, finals = [], []
    offset = 0
    for i, n in enumerate(lengths):
        out, state = gated_delta_rule(
            q[offset : offset + n][None],
            k[offset : offset + n][None],
            v[offset : offset + n][None],
            g[offset : offset + n][None],
            beta[offset : offset + n][None],
            initial[i : i + 1],
        )
        outputs.append(out[0])
        finals.append(state)
        offset += n
    return torch.cat(outputs), torch.cat(finals)


def linear_attention_packed(layer, x, states, lengths, cu, owner):
    if layer.A_log.dtype != torch.float32 or layer.norm.weight.dtype != torch.float32:
        raise ValueError("A_log和门控Norm权重必须保持FP32")
    count = len(lengths)
    mixed = layer.in_proj_qkv(x)
    z, a, b = layer.project_aux(x)
    z = z.reshape(-1, layer.num_v_heads, layer.head_v_dim)
    conv = torch.cat(
        [
            s.conv if s else x.new_zeros(1, layer.conv_dim, layer.conv1d.kernel_size[0])
            for s in states
        ]
    )
    recurrent = torch.cat(
        [
            s.recurrent
            if s
            else torch.zeros(
                1,
                layer.num_v_heads,
                layer.head_k_dim,
                layer.head_v_dim,
                device=x.device,
                dtype=torch.float32,
            )
            for s in states
        ]
    )
    if x.device.type == "cuda":
        if layer.conv1d.bias is not None:
            raise ValueError("packed DeltaNet CUDA卷积当前只支持无bias")
        output = torch.empty_like(mixed)
        new_conv = torch.empty_like(conv)
        width = layer.conv1d.kernel_size[0]
        _conv_tokens[(len(x), triton.cdiv(layer.conv_dim, 256))](
            mixed,
            layer.conv1d.weight,
            conv,
            cu,
            owner,
            output,
            layer.conv_dim,
            width,
            256,
            enable_fp_fusion=False,
        )
        _conv_state[(count, triton.cdiv(layer.conv_dim, 256))](
            mixed, conv, cu, new_conv, layer.conv_dim, width, 256
        )
    else:
        pieces, conv_parts = [], []
        offset = 0
        for i, n in enumerate(lengths):
            part, next_conv = layer.conv1d(
                mixed[offset : offset + n][None], conv[i : i + 1]
            )
            pieces.append(part[0])
            conv_parts.append(next_conv)
            offset += n
        output, new_conv = torch.cat(pieces), torch.cat(conv_parts)
    q, k, v = output.split((layer.key_dim, layer.key_dim, layer.value_dim), -1)
    q, k = (t.reshape(-1, layer.num_k_heads, layer.head_k_dim) for t in (q, k))
    v = v.reshape(-1, layer.num_v_heads, layer.head_v_dim)
    if layer.num_v_heads != layer.num_k_heads:
        q, k = (
            t.repeat_interleave(layer.num_v_heads // layer.num_k_heads, 1)
            for t in (q, k)
        )
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
    attended, next_recurrent = packed_recurrence(
        q, k, v, g, b.sigmoid(), recurrent, cu, lengths
    )
    attended = layer.norm(
        attended.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim)
    )
    result = layer.out_proj(attended.reshape(-1, layer.value_dim))
    return result, [
        Qwen35DeltaState(new_conv[i : i + 1], next_recurrent[i : i + 1])
        for i in range(count)
    ]
