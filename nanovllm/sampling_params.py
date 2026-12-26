from dataclasses import dataclass


# 每个请求的生成设置；slots 限制实例属性并减少对象开销。
@dataclass(slots=True)
class SamplingParams:
    # 温度作用于 logits：较低时分布更集中，较高时分布更平缓。
    temperature: float = 1.0
    # 最多生成的 token 数，不包含输入 prompt。
    max_tokens: int = 64
    # 是否忽略模型的结束标记；基准测试用它控制输出长度。
    ignore_eos: bool = False

    def __post_init__(self):
        # 此实现要求正温度，不支持 temperature=0 的贪心采样。
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
