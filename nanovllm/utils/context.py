from dataclasses import dataclass
import torch


# 本轮前向共享的元数据，供 Attention 和 LM Head 使用，避免逐层传递许多参数。
@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    # prefill 的累计 Q/K 长度数组，描述展平批次中不同请求的边界。
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    # 每个本轮 token 对应的物理缓存槽位，-1 表示不写入。
    slot_mapping: torch.Tensor | None = None
    # decode 时每个请求的有效历史长度，包含本轮 token。
    context_lens: torch.Tensor | None = None
    # 每个请求的逻辑块到物理块映射，供分页缓存注意力寻址。
    block_tables: torch.Tensor | None = None

# 每个进程各自维护上下文；当前实现按顺序执行批次，不能并发覆盖同一进程的上下文。
_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

# 一轮执行后清空元数据，避免后续前向误用上一轮的缓存地址或长度。
def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
