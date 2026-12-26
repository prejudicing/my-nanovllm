# 第十四步：Full Attention的分页KV存储与参考读取

上一节预分配了线性注意力状态，Full Attention仍保存连续的动态K/V。
本步新增`nanovllm/layers/qwen35_paged_kv.py`，将Full Attention历史也保存在物理块池中，
并接入独立Qwen3.5引擎。原Qwen3路径不变。

## 一张块表管理所有Full Attention层

物理张量形状为：

```
storage: [2, Full层数, 物理块总数, 每块token数, KV头数, head_dim]
          │
          └─ 0为K，1为V
```

这里的层数只统计Full Attention。Gated DeltaNet仍使用上一节的conv/recurrent池。
同一个block_id在每个Full层各有一份缓存空间，层之间不会覆盖。

假设为了演示将块大小设为4，请求A和B交错到达：

```
A首先计算3个token： block_table[A] = [0]
B计算4个token：     block_table[B] = [1]
A再计算6个token：   block_table[A] = [0, 2, 3]

A的逻辑位置： 0 1 2 3 | 4 5 6 7 | 8
A的物理块：      0   |    2    | 3
块内偏移：   0 1 2 3 | 0 1 2 3 | 0
```

A的物理块无需连续。A追加时先填满块0的末尾，再写块2，最后写块3。
生产引擎仍按256 token一块规划；单元测试使用小块来清楚地检查跨块行为。

位置p的地址转换仍是熟悉的公式：

```
逻辑块下标 = p // block_size
物理块编号 = block_table[逻辑块下标]
块内偏移   = p % block_size
线性槽位   = 物理块编号 * block_size + 块内偏移
```

当前可读实现直接用张量下标写`[K或V, 层, 物理块, 块内位置]`，
尚未构建供融合内核使用的GPU slot_mapping张量。

## 请求状态现在保存什么

启用分页后，`Qwen35ModelState.layers`中的Full Attention项变为`Qwen35PagedKV`：

- `pool`：实际存储所在的池。
- `seq_id`和`generation`：请求身份与生命周期版本。
- `layer_index`：该层在Full层集合中的下标。
- `num_tokens`：该句柄可读取的已计算token数。
- `block_table`：逻辑块到物理块的映射。

句柄不保留一份连续历史KV。`read()`按块表选择物理块、恢复逻辑顺序，
去掉最后一块未写入的尾部，返回`[1, KV头数, 历史token数, head_dim]`的K/V。
返回值是独立张量，修改它不会修改池。

generation防止旧句柄误读复用后的物理块。例如A释放后，块0被B使用，
A旧句柄再调用`read()`会报错；即使再次使用同一seq_id，也不能绕过版本检查。
请求持续追加时，旧句柄仍可读其原有前缀，直到请求释放。
线性状态仍是借用的双bank视图，不能据此把整个模型状态当永久快照。

## 一轮计算如何提交

本步采用可检查、可重试的参考流程：

```
旧分页KV句柄
    ↓ 按块表读取
连续历史KV + 当前投影得到的新KV
    ↓ 参考Attention计算
本轮临时完整KV、线性新状态、logits
    ↓ 采样成功
线性状态写入非活跃bank
    ↓
分页池只复制旧长度之后的新KV
    ↓ 全部请求、全部层都复制成功
发布新块表和缓存长度，切换线性bank
    ↓
Scheduler推进Sequence的缓存计数、同步block_table、追加采样token
```

注意：这是参考实现的顺序。原nano-vllm的高效路径是在Attention中先写物理缓存，
再直接从缓存计算注意力。本步仍通过临时连续KV完成计算，成功后才提交分页存储；
不能把它理解为已经接通FlashAttention的分页接口。

`append_many()`接收完整KV，但把旧前缀视为不可变，只复制新增后缀，
不会每轮把完整历史重新写回物理池。它也不是修改旧前缀的接口。

写入失败时，未提交后缀可能含有部分数据，但旧长度和块表不会发布。
新申请的物理块全部归还，旧有效前缀保持不变；下一次重试覆盖无效后缀。
线性状态bank也不会切换，避免两类缓存推进到不同轮次。

## 分配与释放

- 请求首次成功计算时按本轮已缓存长度分配块。
- 后续计算仅在跨块时申请新块，未填满的末块继续使用。
- 完成、取消和显式抢占都会释放该请求的全部KV块及线性状态slot。
- 抢占后保留token历史，从头重算两类状态。
- 暂不跨请求共享前缀，也没有前缀哈希索引或自动显存抢占策略。

为了先验证分页寻址，本步按`capacity × ceil(max_model_len / block_size)`
预分配物理块总数，沿用上一节的保守容量规划。有效slot范围内、长度合法的请求
有足够物理块，因此还没有实现少块超额接入与自动抢占。

## 使用方式

Python入口显式开启，避免原先未指定长度上限的调用突然预分配整个模型位置范围：

```python
engine = Qwen35Engine.from_pretrained(
    'models/Qwen3.5-0.8B-reference',
    max_requests=2,
    max_model_len=256,
    cache_budget_bytes=64 * 2**20,
    use_paged_kv=True,
    greedy=True,
)
```

CLI默认启用分页，使用`--no-paged-kv`可保留线性池并对照动态Full KV：

```
.venv-qwen35-ref/bin/python scripts/run_qwen35_engine.py \
  --dtype float32 --cache-budget-mib 64 --trace \
  --output artifacts/qwen35-engine-paged-kv-fp32

.venv-qwen35-ref/bin/python -m unittest discover -s tests -v
```

`cache_stats()`新增实际KV池字节数、总块数、已用块数和空闲块数。
启用分页后，上一节的`kv_reservation_bytes`对应实际预分配的KV池大小。
完成后`kv_used_blocks`归零，预分配存储仍保留供复用，直到关闭引擎。

预算仍不包括模型权重、前向激活、按块表重建的连续KV、拼接副本及其他临时张量，
所以依然不是总显存硬上限。长序列Attention仍构造显式得分矩阵，本步不宣称加速或降低峰值显存。

## 验证范围

新增测试覆盖不连续块表、分块追加、完整/部分块边界、多请求和多层隔离、
物理块不足、失效句柄、整批复制失败回滚、BF16 CUDA存储、256-token跨块decode、
分块prefill抢占重算、取消复用，以及真实0.8B逐轮logits与动态KV对照。

下一步可以在这些寻址和生命周期测试的保护下，替换临时连续KV路径，接入直接读取分页缓存的Attention算子。

本轮验证结果：参考环境完整测试76项通过。RTX 3060上使用真实0.8B检查点、
FP32、64 MiB缓存规划预算运行两条请求，实际线性池39.375 MiB、分页KV池6 MiB，
生成token与上一步动态KV报告完全一致。trace显示块占用在0与1之间变化，
请求结束后归还物理块；报告保存在`artifacts/qwen35-engine-paged-kv-fp32/report.json`。

后续进展：第十五步已提供可选直接分页读取的Flash后端，见[qwen35-flash-attention.md](qwen35-flash-attention.md)。本节连续历史重建路径继续作为reference后端保留。
