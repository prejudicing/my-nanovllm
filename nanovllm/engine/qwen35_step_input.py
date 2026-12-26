"""每轮最小图文输入：绝对位置与本段需要注入的视觉特征。"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Qwen35StepInput:
    positions: torch.Tensor
    image_offsets: torch.Tensor | None = None
    image_features: torch.Tensor | None = None


def step_input(seq, start, end):
    ready = getattr(seq, "step_input", None)
    if ready is not None:
        return ready
    multimodal = getattr(seq, "multimodal_input", None)
    if multimodal is None:
        return None
    positions = torch.arange(start, end).expand(3, -1).clone() + multimodal.rope_delta
    stop = min(end, len(multimodal.token_ids))
    if start < stop:
        positions[:, : stop - start] = multimodal.positions[:, start:stop]
    selected = (multimodal.image_offsets >= start) & (multimodal.image_offsets < end)
    if selected.any():
        return Qwen35StepInput(
            positions,
            multimodal.image_offsets[selected] - start,
            multimodal.image_features[selected],
        )
    return Qwen35StepInput(positions)


def embed_step(model, ids, step):
    embeds = model.model.embed_tokens(ids)
    if step.image_features is not None:
        embeds[0, step.image_offsets.to(ids.device)] = step.image_features.to(
            device=ids.device, dtype=embeds.dtype
        )
    return {
        "positions": step.positions[:, None].to(ids.device),
        "inputs_embeds": embeds,
    }
