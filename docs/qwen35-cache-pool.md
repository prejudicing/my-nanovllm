# 第十三步：混合缓存预算与线性状态池

本步把CPU侧的“请求ID → 状态对象”推进为预分配张量池。实现位于
`nanovllm/engine/qwen35_cache.py`，默认接入独立的`Qwen35Engine`。
原Qwen3引擎不受影响。

## 先区分两类缓存

Full Attention每处理一个token，就增加该层的一份K/V，需要随序列增长。
Gated DeltaNet用固定大小的卷积状态和循环矩阵概括历史，状态大小不随序列长度增长。
因此，不能把两者都当成256个token的KV块。

`Qwen35CacheLayout`根据检查点层类型、头数、维度和精度计算字节数：

```
每请求卷积状态 = 线性层数 × conv_channels × kernel_width × 元素字节数
每请求循环状态 = 线性层数 × value_heads × key_dim × value_dim × 4
每token的Full KV = 2 × Full层数 × KV头数 × head_dim × 元素字节数
每KV块 = block_size × 每token的Full KV
```

循环矩阵始终FP32。以本地Qwen3.5-0.8B、BF16投影为例：

| 内容 | 占用 |
|---|---:|
| 每请求18层卷积状态 | 864 KiB |
| 每请求18层循环状态 | 18 MiB |
| 每请求单份线性状态合计 | 18.84375 MiB |
| 每请求双缓冲线性状态 | 37.6875 MiB |
| 每token的6层Full KV | 12 KiB |
| 每256 token的Full KV块 | 3 MiB |

## 为什么有两个bank

池的形状分别为：

```
conv_pool:      [2, 线性层数, 请求容量, conv_channels, kernel_width]
recurrent_pool: [2, 线性层数, 请求容量, value_heads, key_dim, value_dim]
```

例如A占slot 0，当前有效状态在bank 0。本轮先从旧状态计算新状态，再复制进bank 1。
只有整轮所有请求都复制成功，才统一切换有效bank。下一轮反向写入bank 0。
这样，某个请求复制过程中抛出异常时，之前有效的整轮状态仍可重试。
执行器也会释放失败轮次中新预留的slot，避免泄漏。

模型前向当前仍创建临时新状态，再复制到池；尚未实现直接写池的融合算子，
所以此步不承诺加速或消除临时分配。双缓冲还会多用一份持久状态内存。

`get()`返回池内借用视图。不要把它当长期快照：后续提交、释放和slot复用可能覆盖底层数据。
需要保存快照时应显式clone。取消、完成、抢占释放的是slot的使用权；
池本身继续保留供后续请求复用，`close()`才去掉引擎持有的池张量引用。
外部仍持有视图时，对应存储可能继续存活。

## 预算如何影响调度

`Qwen35CachePlan`按每条请求的最大长度预留Full KV的逻辑字节数，块数向上取整：

```
每请求规划量 = 双份线性状态 + ceil(max_model_len / block_size) × KV块字节数
有效请求容量 = min(请求容量配置, budget_bytes // 每请求规划量)
```

BF16、max_model_len=2048、预算256 MiB、请求容量8时，有效容量为4：
线性池150.75 MiB + Full KV逻辑预留96 MiB = 246.75 MiB。
预算不足一条请求时，在创建池前报错。容量降低后，调度器利用已有slot容量判断，
优先让在运行请求继续完成，再接入等待请求。

**只有线性状态池实际预分配。Full KV仍为动态张量，尚未分页。**
此预算没有包括模型权重、前向激活、临时新状态、KV拼接瞬时副本及分配器开销，
也没有根据空闲显存自动调参，因此不是防止OOM的总显存硬上限。
`cache_stats()`分别报告实际线性池字节数和Full KV逻辑预留，便于区分。

## 运行与验证

```
.venv-qwen35-ref/bin/python scripts/run_qwen35_engine.py \
  --dtype float32 --cache-budget-mib 64 --trace \
  --output artifacts/qwen35-engine-state-pool-fp32

.venv-qwen35-ref/bin/python -m unittest discover -s tests -v
```

此示例的FP32规划使两个候选slot缩减为一个，能观察第二个请求等待第一个完成。
使用`--no-state-pool`可对照原对象管理方式；该选项不能同时配置缓存预算。

测试覆盖字节计算、预算降容、池视图与复用、精度、整批提交失败回滚、
失败轮次新slot释放、池化与非池化生成一致性，以及请求生命周期。
下一步再把Full Attention的动态KV改为物理块池和块表寻址。

本轮RTX 3060实测：FP32、64 MiB逻辑缓存预算、最大长度256，容量从2降为1。
实际线性池占39.375 MiB，Full KV逻辑预留6 MiB；第二个请求在第一个释放后接入。
两条请求分别输出` Paris.\nThe`与` Tokyo.\nThe`，token ID与上一步未池化结果完全一致。
结束后活跃slot为0，持久池保留用于复用。报告位于
`artifacts/qwen35-engine-state-pool-fp32/report.json`。

后续进展：第十四步已提供可选Full KV分页池，见[qwen35-paged-kv.md](qwen35-paged-kv.md)。本节描述的是第十三步时的动态Full KV对照路径。
