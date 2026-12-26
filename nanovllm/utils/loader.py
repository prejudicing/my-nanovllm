import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


# 普通参数直接复制完整权重；并行或合并参数使用绑定的专用加载函数。
def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


# 遍历本地 safetensors 检查点，将 Hugging Face 参数映射到本实现的模块。
def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        # 在 CPU 上读取权重，由参数加载函数复制到模型所在设备。
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 独立 q/k/v 或 gate/up 权重写入合并参数的对应区域，并完成本 rank 分片。
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                # 不属于合并映射的参数，使用专用分片加载函数或默认完整复制。
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
