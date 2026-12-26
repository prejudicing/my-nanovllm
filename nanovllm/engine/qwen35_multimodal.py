"""静态图片请求：CPU预处理、三轴位置和可跨分块/重算复用的视觉特征。"""

from dataclasses import dataclass
from pathlib import Path

import torch


def image_positions(token_ids, image_grid_thw, image_token_id, merge_size):
    if not token_ids or merge_size <= 0:
        raise ValueError('需要非空token和正的merge大小')
    grids = image_grid_thw.tolist()
    result = torch.empty(3, len(token_ids), dtype=torch.long)
    index, current, image_index = 0, 0, 0
    while index < len(token_ids):
        if token_ids[index] != image_token_id:
            stop = index + 1
            while stop < len(token_ids) and token_ids[stop] != image_token_id:
                stop += 1
            result[:, index:stop] = torch.arange(stop-index)[None] + current
            current += stop-index
        else:
            if image_index >= len(grids):
                raise ValueError('图片占位token没有对应图片网格')
            t, h, w = grids[image_index]
            if t != 1 or h <= 0 or w <= 0 or h % merge_size or w % merge_size:
                raise ValueError('仅支持静态图片和可合并的空间网格')
            h, w = h // merge_size, w // merge_size
            stop = index + h*w
            if token_ids[index:stop] != [image_token_id] * (h*w):
                raise ValueError('图片占位token数量与视觉网格不一致')
            result[:, index:stop] = torch.stack((torch.zeros(h*w, dtype=torch.long),
                torch.arange(h).repeat_interleave(w), torch.arange(w).repeat(h))) + current
            current += max(h, w)
            image_index += 1
        index = stop
    if image_index != len(grids):
        raise ValueError('存在没有占位token的图片')
    return result, int(result.max()) + 1 - len(token_ids)


@dataclass(frozen=True, slots=True)
class Qwen35ImageInputs:
    token_ids: list[int]
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor
    positions: torch.Tensor
    rope_delta: int


@dataclass(frozen=True, slots=True)
class Qwen35MultimodalInput:
    token_ids: list[int]
    positions: torch.Tensor
    rope_delta: int
    image_offsets: torch.Tensor
    image_features: torch.Tensor

    def validate(self, hidden_size, dtype):
        length = len(self.token_ids)
        if (self.positions.device.type != 'cpu' or self.positions.dtype != torch.long
                or self.positions.shape != (3, length) or (self.positions < 0).any()
                or self.rope_delta != int(self.positions.max()) + 1 - length):
            raise ValueError('多模态位置形状、设备或rope_delta不一致')
        if (self.image_offsets.device.type != 'cpu' or self.image_offsets.dtype != torch.long
                or self.image_offsets.ndim != 1 or (self.image_offsets < 0).any()
                or (self.image_offsets >= length).any()
                or (self.image_offsets[1:] <= self.image_offsets[:-1]).any()
                or self.image_features.device.type != 'cpu' or self.image_features.dtype != dtype
                or self.image_features.shape != (len(self.image_offsets), hidden_size)):
            raise ValueError('图片特征和占位偏移的形状、顺序、精度或设备不符')

    def model_inputs(self, model, input_ids, start, end):
        device = input_ids.device
        positions = torch.arange(start, end).expand(3, -1).clone() + self.rope_delta
        stop = min(end, len(self.token_ids))
        if start < stop:
            positions[:, :stop-start] = self.positions[:, start:stop]
        embeds = model.model.embed_tokens(input_ids)
        selected = (self.image_offsets >= start) & (self.image_offsets < end)
        if selected.any():
            offsets = (self.image_offsets[selected] - start).to(device)
            embeds[0, offsets] = self.image_features[selected].to(device=device, dtype=embeds.dtype)
        return {'positions': positions.unsqueeze(1).to(device), 'inputs_embeds': embeds}


class Qwen35ImageProcessor:
    def __init__(self, tokenizer, image_processor, config):
        self.tokenizer, self.image_processor, self.config = tokenizer, image_processor, config

    @classmethod
    def from_pretrained(cls, path, tokenizer, config, min_pixels=65536, max_pixels=262144):
        from transformers import Qwen2VLImageProcessor
        if not 0 < min_pixels <= max_pixels:
            raise ValueError('图片像素预算需要满足0 < min_pixels <= max_pixels')
        processor = Qwen2VLImageProcessor.from_pretrained(path, local_files_only=True,
            size={'shortest_edge': min_pixels, 'longest_edge': max_pixels})
        return cls(tokenizer, processor, config)

    def encode(self, messages, enable_thinking=False):
        from PIL import Image
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages需要为非空消息列表')
        images, normalized = [], []
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get('role'), str):
                raise ValueError('每条消息需要role和content')
            content = message.get('content')
            if isinstance(content, str):
                normalized.append({**message, 'content': content})
                continue
            if not isinstance(content, list):
                raise ValueError('content需要为文本或图文内容列表')
            items = []
            for item in content:
                if not isinstance(item, dict):
                    raise ValueError('图文内容项需要为字典')
                if item.get('type') == 'image':
                    source = item.get('image', item.get('path'))
                    if isinstance(source, (str, Path)):
                        with Image.open(source) as image:
                            images.append(image.convert('RGB'))
                    elif isinstance(source, Image.Image):
                        images.append(source.convert('RGB').copy())
                    else:
                        raise ValueError('图片需要本地文件路径或PIL.Image')
                    items.append({'type': 'image'})
                elif item.get('type') == 'text' and isinstance(item.get('text'), str):
                    items.append({'type': 'text', 'text': item['text']})
                else:
                    raise ValueError('当前只支持text/image内容，尚不支持视频或其他模态')
            normalized.append({**message, 'content': items})
        text = self.tokenizer.apply_chat_template(normalized, tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking)
        image_token = self.tokenizer.convert_ids_to_tokens(self.config.image_token_id)
        parts = text.split(image_token)
        if len(parts) - 1 != len(images):
            raise ValueError('聊天模板中的图片占位符与输入图片数不一致')
        grids = torch.empty((0, 3), dtype=torch.long)
        pixels = None
        if images:
            prepared = self.image_processor(images=images, return_tensors='pt')
            grids, pixels = prepared['image_grid_thw'], prepared['pixel_values']
            expanded = parts[0]
            for i, grid in enumerate(grids):
                count = int(grid.prod()) // self.config.vision_config.spatial_merge_size**2
                expanded += image_token * count + parts[i+1]
            text = expanded
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        positions, delta = image_positions(ids, grids, self.config.image_token_id,
                                            self.config.vision_config.spatial_merge_size)
        return Qwen35ImageInputs(ids, pixels, grids, positions, delta)
