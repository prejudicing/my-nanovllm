"""Qwen3.5静态图片Vision Encoder的可读单卡实现。"""

from math import isqrt
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open


class Qwen35VisionMLP(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.linear_fc1 = nn.Linear(config.hidden_size, config.intermediate_size, device=device, dtype=dtype)
        self.linear_fc2 = nn.Linear(config.intermediate_size, config.hidden_size, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate='tanh'))


class Qwen35VisionPatchEmbed(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.shape = (config.in_channels, config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, self.shape[1:],
                              stride=self.shape[1:], device=device, dtype=dtype)

    def forward(self, pixels):
        return self.proj(pixels.reshape(-1, *self.shape).to(self.proj.weight.dtype)).flatten(1)


class Qwen35VisionAttention(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.heads = config.num_heads
        self.head_dim = config.hidden_size // self.heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, device=device, dtype=dtype)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, device=device, dtype=dtype)

    def forward(self, x, lengths, cos, sin):
        q, k, v = self.qkv(x).reshape(len(x), 3, self.heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        def rotate(tensor):
            value = tensor.float()
            a, b = value.chunk(2, -1)
            return (value * cos[:, None] + torch.cat((-b, a), -1) * sin[:, None]).to(tensor.dtype)
        q, k = rotate(q), rotate(k)
        results = []
        # 每张图独立做双向Attention，禁止不同图片互相读取patch。
        for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
            qi, ki, vi = (t.transpose(0, 1).unsqueeze(0) for t in (qi, ki, vi))
            score = (qi @ ki.transpose(-1, -2)) * self.head_dim ** -.5
            probability = score.softmax(-1, dtype=torch.float32).to(q.dtype)
            results.append((probability @ vi).transpose(1, 2).reshape(-1, self.heads * self.head_dim))
        return self.proj(torch.cat(results))


class Qwen35VisionBlock(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.attn = Qwen35VisionAttention(config, device, dtype)
        self.mlp = Qwen35VisionMLP(config, device, dtype)

    def forward(self, x, lengths, cos, sin):
        x = x + self.attn(self.norm1(x), lengths, cos, sin)
        return x + self.mlp(self.norm2(x))


class Qwen35VisionMerger(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        self.width = config.hidden_size * config.spatial_merge_size ** 2
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6, device=device, dtype=dtype)
        self.linear_fc1 = nn.Linear(self.width, self.width, device=device, dtype=dtype)
        self.linear_fc2 = nn.Linear(self.width, config.out_hidden_size, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear_fc2(F.gelu(self.linear_fc1(self.norm(x).reshape(-1, self.width))))


class Qwen35VisionModel(nn.Module):
    def __init__(self, config, device=None, dtype=None):
        super().__init__()
        if (config.hidden_size % config.num_heads or config.hidden_size // config.num_heads % 4
                or config.hidden_act != 'gelu_pytorch_tanh' or getattr(config, 'deepstack_visual_indexes', [])):
            raise ValueError('当前视觉实现需要合法头维度、GELU tanh且不启用deepstack')
        self.config = config
        self.grid_side = isqrt(config.num_position_embeddings)
        if self.grid_side ** 2 != config.num_position_embeddings:
            raise ValueError('视觉位置表必须为正方形')
        self.patch_embed = Qwen35VisionPatchEmbed(config, device, dtype)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size, device=device, dtype=dtype)
        self.blocks = nn.ModuleList([Qwen35VisionBlock(config, device, dtype) for _ in range(config.depth)])
        self.merger = Qwen35VisionMerger(config, device, dtype)

    def _positions(self, grids):
        device, dtype = self.pos_embed.weight.device, self.pos_embed.weight.dtype
        merge = self.config.spatial_merge_size
        positional, coordinates = [], []
        for _, h, w in grids:
            # 位置表先双线性插值，再按空间merge的patch排列顺序重排。
            rows, cols = torch.linspace(0, self.grid_side - 1, h), torch.linspace(0, self.grid_side - 1, w)
            rf, cf = rows.int(), cols.int()
            rc, cc = (rf + 1).clamp(max=self.grid_side - 1), (cf + 1).clamp(max=self.grid_side - 1)
            dr, dc = rows - rf, cols - cf
            indices = torch.stack([(r[:, None] * self.grid_side + c[None]).flatten()
                                   for r, c in ((rf, cf), (rf, cc), (rc, cf), (rc, cc))]).to(device)
            weights = torch.stack([((1-dr)[:, None]*(1-dc)[None]).flatten(),
                                   ((1-dr)[:, None]*dc[None]).flatten(),
                                   (dr[:, None]*(1-dc)[None]).flatten(),
                                   (dr[:, None]*dc[None]).flatten()]).to(device=device, dtype=dtype)
            values = self.pos_embed(indices) * weights[:, :, None]
            interpolated = values[0] + values[1] + values[2] + values[3]
            order = torch.arange(h*w, device=device).reshape(h//merge, merge, w//merge, merge).permute(0, 2, 1, 3).flatten()
            positional.append(interpolated[order])
            coordinates.append(torch.stack((order // w, order % w), dim=-1))
        positions, coords = torch.cat(positional), torch.cat(coordinates)
        dim = self.config.hidden_size // self.config.num_heads // 2
        inv = 1 / (10000. ** (torch.arange(0, dim, 2, device=device).float() / dim))
        angles = (coords.float().unsqueeze(-1) * inv).flatten(1)
        angles = torch.cat((angles, angles), -1)
        return positions, angles.cos(), angles.sin()

    def forward(self, pixel_values, grid_thw):
        grids = grid_thw.tolist()
        merge = self.config.spatial_merge_size
        if not grids or any(t != 1 or h <= 0 or w <= 0 or h % merge or w % merge for t, h, w in grids):
            raise ValueError('当前仅支持静态图片，网格H/W需要可被空间merge整除')
        lengths = [h*w for _, h, w in grids]
        expected_width = self.config.in_channels * self.config.temporal_patch_size * self.config.patch_size**2
        if pixel_values.shape != (sum(lengths), expected_width):
            raise ValueError('图片patch数量或展开维度与网格不一致')
        if pixel_values.device != self.pos_embed.weight.device:
            raise ValueError('图片patch与Vision Encoder必须在同一设备')
        positional, cos, sin = self._positions(grids)
        hidden = self.patch_embed(pixel_values) + positional
        for block in self.blocks:
            hidden = block(hidden, lengths, cos, sin)
        return self.merger(hidden)

    @torch.no_grad()
    def load_weights(self, path):
        parameters, loaded = dict(self.named_parameters()), set()
        for file in sorted(Path(path).glob('*.safetensors')):
            with safe_open(file, framework='pt', device='cpu') as weights:
                for name in weights.keys():
                    if not name.startswith('model.visual.'):
                        continue
                    key = name.removeprefix('model.visual.')
                    tensor = weights.get_tensor(name)
                    if key not in parameters or key in loaded or parameters[key].shape != tensor.shape:
                        raise ValueError(f'未知、重复或形状不符的视觉权重：{name}')
                    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        raise ValueError(f'暂不支持量化视觉权重：{name}')
                    parameters[key].copy_(tensor)
                    loaded.add(key)
        if parameters.keys() - loaded:
            raise ValueError(f'缺少视觉权重：{sorted(parameters.keys() - loaded)}')
        return {'loaded': len(loaded)}
