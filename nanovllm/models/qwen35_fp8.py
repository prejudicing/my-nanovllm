"""CPU safetensors loader for block-scaled FP8. Slice before expanding scales."""

from contextlib import ExitStack
import json
from pathlib import Path
import torch
from safetensors import safe_open


def local_slice(model, name, t):
    rank, size = getattr(model, "tp_rank", 0), getattr(model, "tp_size", 1)
    rows = torch.arange(t.shape[0])
    cols = None
    if size == 1:
        return t, rows, cols

    def part(indices):
        return indices.chunk(size)[rank]

    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        width = (len(rows) + size - 1) // size
        rows = rows[rank * width : (rank + 1) * width]
    elif ".in_proj_qkv." in name or ".conv1d." in name:
        c = model.config
        k = c.linear_num_key_heads * c.linear_key_head_dim
        v = c.linear_num_value_heads * c.linear_value_head_dim
        rows = torch.cat([part(x) for x in rows.split([k, k, v])])
    elif name.endswith((".o_proj.weight", ".down_proj.weight", ".out_proj.weight")):
        cols = part(torch.arange(t.shape[1]))
        return t.narrow(1, rank * len(cols), len(cols)), rows, cols
    elif any(
        "." + key + "." in name
        for key in (
            "q_proj",
            "k_proj",
            "v_proj",
            "in_proj_z",
            "in_proj_a",
            "in_proj_b",
            "gate_proj",
            "up_proj",
        )
    ) or name.endswith((".dt_bias", ".A_log")):
        rows = part(rows)
    else:
        return t, rows, cols
    return t.index_select(0, rows), rows, cols


def dequant(t, scale, rows, cols, shape, block, *, dtype=torch.float32):
    if (
        t.ndim != 2
        or len(block) != 2
        or min(block) <= 0
        or not scale.is_floating_point()
    ):
        raise ValueError("仅支持二维FP8分块权重")
    br, bc = block
    if scale.shape != ((shape[0] + br - 1) // br, (shape[1] + bc - 1) // bc):
        raise ValueError("FP8 scale形状错误")
    if cols is None:
        cols = torch.arange(t.shape[1])
    # 分片可能跨越 Q/K/V 的非连续行。行号始终使用原矩阵坐标。
    # 列按完整 scale 块切分时，每 128 列只取一次 scale，避免逐元素索引。
    out = torch.empty_like(t, dtype=dtype)
    scale = scale.float()
    row_blocks = rows // br
    col_blocks = cols // bc
    aligned = len(cols) % bc == 0 and torch.equal(
        col_blocks, col_blocks[::bc].repeat_interleave(bc)
    )
    for start in range(0, len(rows), 512):
        chunk = slice(start, start + 512)
        r = row_blocks[chunk, None]
        values = t[chunk].float()
        if aligned:
            factors = scale[r, col_blocks[None, ::bc]]
            values = (values.unflatten(1, (-1, bc)) * factors.unsqueeze(-1)).flatten(1)
        else:
            values = values * scale[r, col_blocks[None, :]]
        out[chunk].copy_(values)
    return out


@torch.no_grad()
def load_fp8(model, path):
    # 一个 checkpoint 分片只解析一次文件头，加载失败也关闭所有映射。
    with ExitStack() as stack:
        return _load_fp8(model, Path(path), stack)


def _load_fp8(model, path, stack):
    cfg = json.loads((path / "config.json").read_text())
    quant = cfg.get("quantization_config") or cfg.get("text_config", {}).get(
        "quantization_config", {}
    )
    block = quant.get("weight_block_size") or (128, 128)
    files = {}
    for file in sorted(path.glob("*.safetensors")):
        handle = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
        for key in handle.keys():
            if key in files:
                raise ValueError(f"重复权重 {key}")
            files[key] = handle

    def read(key):
        if key not in files:
            raise ValueError(f"缺少FP8权重或scale {key}")
        return files[key].get_tensor(key)

    params = dict(model.named_parameters())
    loaded = set()
    count = 0
    for key in files:
        if key.startswith(("model.visual.", "mtp.")) or key.endswith("_scale_inv"):
            continue
        name = key.replace("model.language_model.", "model.")
        if name == "lm_head.weight" and model.config.tie_word_embeddings:
            name = "model.embed_tokens.weight"
        if name not in params:
            raise ValueError(f"未知权重 {key}")
        target = params[name]
        full = read(key)
        t, rows, cols = local_slice(model, name, full)
        if full.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            t = dequant(
                t,
                read(key + "_scale_inv"),
                rows,
                cols,
                full.shape,
                block,
                dtype=target.dtype,
            )
            count += 1
        elif full.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"不支持的权重类型 {key}")
        if (
            name in ("model.embed_tokens.weight", "lm_head.weight")
            and hasattr(model, "tp_size")
            and full.shape[0] == model.config.vocab_size
        ):
            t = torch.nn.functional.pad(t, (0, 0, 0, target.shape[0] - len(rows)))
        if t.shape != target.shape or (
            name in loaded and not torch.equal(target, t.to(target))
        ):
            raise ValueError(f"权重形状或共享参数不匹配 {key}")
        target.copy_(t)
        loaded.add(name)
    if params.keys() - loaded:
        raise ValueError(f"缺少权重 {params.keys() - loaded}")
    return dict(loaded=len(loaded), fp8=count)
