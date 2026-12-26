"""Single-request greedy MTP prototype with immutable target state snapshots."""

from copy import copy
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open

from nanovllm.layers.qwen35_norm import Qwen35RMSNorm
from nanovllm.models.qwen35 import Qwen35DecoderLayer


class DraftHead(nn.Module):
    def __init__(self, config, device, dtype):
        super().__init__()
        c = copy(config)
        c.layer_types = ["full_attention"]
        h = c.hidden_size
        self.layers = nn.ModuleList(
            [Qwen35DecoderLayer(c, 0, device=device, dtype=dtype)]
        )
        self.fc = nn.Linear(2 * h, h, bias=False, device=device, dtype=dtype)
        for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
            setattr(
                self,
                name,
                Qwen35RMSNorm(h, c.rms_norm_eps).to(device=device, dtype=dtype),
            )

    def load(self, path):
        weights = {}
        for file in Path(path).glob("*.safetensors"):
            with safe_open(file, framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key.startswith("mtp."):
                        weights[key[4:]] = f.get_tensor(key)
        self.load_state_dict(weights, strict=True)
        return self.eval()

    def forward(self, embed, hidden, positions, past):
        x = self.fc(
            torch.cat(
                (self.pre_fc_norm_embedding(embed), self.pre_fc_norm_hidden(hidden)), -1
            )
        )
        x, state = self.layers[0](x, positions, past)
        return self.norm(x[:, -1:]), state


@torch.inference_mode()
def speculate(model, draft, prompt, max_tokens, eos=()):
    """Target state is functional: a rejected two-token branch never mutates its parent."""
    if (
        getattr(model, "tp_size", 1) != 1
        or not prompt
        or max_tokens < 1
        or len(prompt) + max_tokens > model.config.max_position_embeddings
    ):
        raise ValueError("MTP仅支持有效长度的单卡文本输入")
    device = model.model.embed_tokens.weight.device

    def target(tokens, state):
        start = state.num_tokens if state else 0
        pos = torch.arange(start, start + len(tokens), device=device)[None]
        h, s, _ = model.model(torch.tensor([tokens], device=device), pos, state)
        return h, s, pos

    h, state, pos = target(prompt, None)
    current = model.lm_head(h[:, -1]).argmax(-1).item()
    result = [current]
    shifted = prompt[1:] + [current]
    past = None
    accepted = rejected = 0
    while len(result) < max_tokens and current not in eos:
        emb = model.model.embed_tokens(torch.tensor([shifted], device=device))
        dh, past = draft(emb, h, pos, past)
        proposal = model.lm_head(dh).argmax(-1).item()
        snapshot = state
        h, branch, pos = target([current, proposal], snapshot)
        check, bonus = model.lm_head(h).argmax(-1)[0].tolist()
        result.append(check)
        if check == proposal:
            accepted += 1
            state = branch
            if check in eos or len(result) == max_tokens:
                break
            result.append(bonus)
            shifted = [proposal, bonus]
            current = bonus
        else:
            rejected += 1
            # Discard speculative conv, recurrent and full KV. Rebuild just the verified prefix.
            h, state, pos = target([current], snapshot)
            shifted = [check]
            current = check
    return dict(token_ids=result, accepted=accepted, rejected=rejected)
