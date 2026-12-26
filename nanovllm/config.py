import os
from dataclasses import dataclass
from transformers import AutoConfig


# 引擎配置；模型结构从本地 Hugging Face 配置读取。
@dataclass(slots=True)
class Config:
    model: str
    # 一次 prefill 调度允许处理的 token 总数，可将长输入分成多轮。
    max_num_batched_tokens: int = 16384
    # 一次调度最多选择的请求数。
    max_num_seqs: int = 512
    max_model_len: int = 4096
    # 用于估算 KV Cache 容量的 GPU 总显存比例。
    gpu_memory_utilization: float = 0.9
    # 张量并行进程数，每个进程使用一张 GPU。
    tensor_parallel_size: int = 1
    # 为 True 时跳过 CUDA Graph 捕获和回放；算子上的 torch.compile 仍有效。
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    # 每个 KV Cache 块容纳的 token 数；物理块由 BlockManager 管理。
    kvcache_block_size: int = 256
    # 由 ModelRunner 根据显存测量结果填写，初始化时尚未确定。
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 将配置长度限制在模型支持的位置范围内；这里没有做逐请求长度校验。
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
