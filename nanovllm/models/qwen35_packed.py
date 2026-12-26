"""所有层以[sum(lengths),hidden]计算，无token补齐的变长批量。"""

import torch

from nanovllm.layers.qwen35_packed_attention import attention_packed
from nanovllm.layers.qwen35_packed_delta import linear_attention_packed
from nanovllm.models.qwen35_batch import Qwen35BatchOutput


def forward_packed(model, ids, positions, states, lengths, backend, inputs_embeds=None):
    from nanovllm.models.qwen35 import Qwen35ModelState

    if (
        ids.ndim != 1
        or not lengths
        or len(states) != len(lengths)
        or any(n <= 0 for n in lengths)
        or sum(lengths) != len(ids)
        or backend not in ("reference", "flash")
    ):
        raise ValueError("packed输入长度、状态或后端不符")
    for s, n in zip(states, lengths):
        if (
            s is not None
            and (
                not isinstance(s, Qwen35ModelState)
                or len(s.layers) != len(model.model.layers)
            )
        ) or (s.num_tokens if s else 0) + n > model.config.max_position_embeddings:
            raise ValueError("packed历史状态不符或超过模型长度限制")
    cumulative = [0]
    for n in lengths:
        cumulative.append(cumulative[-1] + n)
    cu = torch.tensor(cumulative, device=ids.device, dtype=torch.int32)
    owner = torch.repeat_interleave(
        torch.arange(len(lengths), device=ids.device),
        torch.tensor(lengths, device=ids.device),
        output_size=len(ids),
    )
    if positions is None:
        positions = torch.cat(
            [
                torch.arange(n, device=ids.device) + (s.num_tokens if s else 0)
                for s, n in zip(states, lengths)
            ]
        )
    if positions.shape not in ((len(ids),), (3, len(ids))):
        raise ValueError("packed位置应为[N]或[3,N]")
    hidden = model.model.embed_tokens(ids) if inputs_embeds is None else inputs_embeds
    collected = [[] for _ in states]
    for i, layer in enumerate(model.model.layers):
        normalized = layer.input_layernorm(hidden)
        previous = [s.layers[i] if s else None for s in states]
        if layer.layer_type == "linear_attention":
            mixed, next_states = linear_attention_packed(
                layer.linear_attn, normalized, previous, lengths, cu, owner
            )
        else:
            mixed, next_states = attention_packed(
                layer.self_attn,
                normalized,
                positions,
                previous,
                lengths,
                cu,
                owner,
                backend,
            )
        hidden = hidden + mixed
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        for group, state in zip(collected, next_states):
            group.append(state)
    hidden = model.model.norm(hidden)
    last = hidden[cu[1:].long() - 1]
    next_states = tuple(
        Qwen35ModelState(tuple(items), (s.num_tokens if s else 0) + n)
        for items, s, n in zip(collected, states, lengths)
    )
    return Qwen35BatchOutput(model.lm_head(last), next_states)
