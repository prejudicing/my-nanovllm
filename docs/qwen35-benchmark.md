# 第十六步：可复现的离线性能基准

本步新增`scripts/benchmark_qwen35.py`和纯Python指标计算模块
`nanovllm/utils/qwen35_benchmark.py`，对照同一模型的`reference`与`flash`后端。
两个后端都使用同样的分页KV池和双bank线性状态池，区别只在Full Attention计算及KV暂存路径。

## 先固定测量范围

这是一组离线、同时到达的请求，当前引擎依旧逐请求计算。
它测量CPU调度、模型前向、LM Head、greedy选择、缓存提交及GPU同步合起来的壁钟时间。
不包括模型加载、预热、tokenizer、网络和HTTP响应，也不是单个Attention内核耗时。

每轮测量使用固定seed生成的合成token ID，精确控制各请求输入长度，
固定生成长度并开启`ignore_eos`。这些输入用于性能测试，不是语言质量评测。
原始输入、每个请求生成的token和时间戳均写入JSON，便于复查。

## 一轮实验怎样执行

```
主进程：固定工作负载、保存源代码指纹与配置
    ↓
新子进程：加载模型 → 创建缓存池 → 使用相同工作负载预热
    ↓
等待GPU完成 → 记录显存基线 → 重置峰值统计
    ↓
开始计时 → 所有请求入队 → 循环step并记录token出现时刻
    ↓
请求全部完成 → 读取显存峰值 → 写入本轮结果 → 关闭引擎并退出进程
```

每个后端的每次重复都使用新进程，避免上一轮的张量和分配器缓存残留。
默认重复3次，轮次0顺序reference→flash，轮次1反过来，以此交替。
每个子进程独立预热；预热后不调用`empty_cache()`，保留预热得到的分配器状态。
这不能消除GPU时钟、其他程序负载等环境噪声，所以报告保留全部trial而不只给最快值。

每个`step()`结束后先`torch.cuda.synchronize()`，把GPU计算和缓存复制的完成时间计入。
计时原则和显存统计定义参照[PyTorch CUDA说明](https://docs.pytorch.org/docs/stable/notes/cuda.html)。
这是同步观测基准；额外同步与统计会改变执行开销，结果应在相同测量方式下比较。

## 指标如何计算

所有请求的逻辑到达时刻为t=0，即开始入队之前。
提交请求和排队等待属于请求延迟，token在整个`step()`完成后才被观测到。
同一step产生的多个token使用相同完成时刻；当前不是逐请求实时流式时间戳。

| 指标 | 计算方式 |
|---|---|
| TTFT | 请求首个生成token的完成时刻减去t=0，包含排队与其他请求的计算 |
| TPOT | 每请求`(最后token时刻 - 首token时刻) / (生成数 - 1)`，包含中途prefill带来的停顿 |
| ITL | 同一请求相邻生成token的时间差，保留所有间隔的分布 |
| Output tok/s | 全部生成token数 / 工作负载从入队到最后token完成的总耗时 |
| Prefill processed tok/s | 实际处理的prompt token总数 / 所有prefill step耗时之和 |
| Decode output tok/s | decode阶段实际生成token数 / 所有decode step耗时之和 |

首个生成token通常来自最后一段prefill，计入Output但不计入Decode吞吐。
分块prefill中间段也会计算logits、执行采样，但没有追加到Sequence的结果不算生成token。
只生成一个token时，没有TPOT或ITL；没有decode步骤时，Decode tok/s为`null`，不能填写为0。
Prefill和Decode速率都包含对应step内的完整执行开销，不是纯Attention算子吞吐。

单轮给出请求级分布、步骤级分布和原始时间戳。
汇总时将每次独立trial视为一个样本，对请求级TTFT/TPOT先在该轮内部求均值，
再报告跨trial的均值、p50、p95等。小样本p95采用线性插值，不表示统计上稳定的尾延迟。

## 显存与块占用分别看什么

- `baseline_allocated_bytes`：预热后仍被张量使用的显存，包括模型和预分配的两个池。
- `peak_allocated_bytes`：本轮PyTorch张量显存峰值，同样包括模型和池。
- `peak_extra_allocated_bytes`：峰值减去预热后的allocated基线，表示相对基线的额外峰值。
- `peak_reserved_bytes`：PyTorch分配器的显存占用峰值，可能包含未被张量使用的缓存。
- `peak_kv_used_blocks`：真正分给活跃请求的物理块数量峰值。
- `allocated_kv_pool_bytes`：预分配的整个物理KV池大小，请求结束后仍保留。

`allocated`和`reserved`使用PyTorch统计，不等于整张GPU的峰值占用，
也不包含其他进程或所有CUDA库的显存。CPU模式下相关显存字段记为`null`。

引擎新增两个step观测字段：`kv_used_blocks_after_run`和`active_state_slots_after_run`。
它们在采样完成、postprocess释放请求之前读取，避免“只生成一个token就释放”的请求
在统计中看起来从未占过物理块。结束后的占用仍单独记录并验证为0。

## 运行命令

```
.venv-qwen35-ref/bin/python scripts/benchmark_qwen35.py \
  --prompt-lengths 32 96 --num-requests 2 --max-new-tokens 8 \
  --prefill-budget 32 --warmup 2 --repeat 3 \
  --output artifacts/qwen35-benchmark-rtx3060-bf16
```

默认使用本地Qwen3.5-0.8B、CUDA、BF16、两个请求slot和两个后端。
最大模型长度自动取本轮最长prompt加生成上限，避免意外预分配整个模型位置范围。
`--cache-budget-mib`可降低有效请求容量，让等待队列参与测试。

`--prompt-lengths`按请求下标循环使用，例如`16 48`配3个请求得到长度16、48、16。
每个请求的内容独立由同一个固定seed生成。可用`--seed`更换工作负载，
用`--backends reference`配`--device cpu`检查CPU执行流程，但不能与GPU结果混为一谈。
Flash需要CUDA FP16/BF16，不支持的组合在启动worker前报错。

输出包括：

```
workload.json                    实际输入token和完整运行参数
trial-00-reference.input.json    某次独立实验的参数
trial-00-reference.json          原始请求时间、步骤、显存、环境和指标
trial-00-reference.log           子进程日志
...                             其余后端/重复轮次
report.json                      汇总、逐轮数据及输出一致性
summary.md                       简明对照表
```

环境记录包括GPU、Python、PyTorch、Transformers、FlashAttention、CUDA运行时、CPU线程数和TF32开关。
主报告还保存git提交号、当前Python源码内容指纹、配置内容hash及权重文件名/大小。
源码指纹覆盖未提交的Python改动；权重文件本轮只记录大小，未计算整个检查点的内容hash，
因此还需要保留原有检查点下载版本记录来确认完整权重身份。

## 如何解读结果

先确认两组输入、输出长度、缓存容量和精度一致，再比较吞吐与延迟。
报告会检查同一后端多轮输出是否稳定，并逐轮比较两后端生成token是否相同。
半精度可能导致near-tie候选选择不同，输出差异会明确保留，不静默当作完全相同的生成过程。
若输出不同，即便长度与张量形状相同，也应结合数值对照进一步分析。

当前DeltaNet仍是逐token的可读递推，LM Head和调度也包含在计时内。
所以FlashAttention单层更快，不代表端到端一定大幅加速；短上下文和长上下文的瓶颈可能不同。
本轮结果不能直接用于声称生产在线serving性能、最大并发、压缩收益或长文本精度。
后续应扩展上下文长度/请求数矩阵，再对主要耗时模块做profiling。

单元测试覆盖指标公式、排队时间、无decode、单输出token、分块prefill计数、
最终释放前的块占用、重复实验汇总及输出差异检测。

## RTX 3060本轮实测

配置：本地Qwen3.5-0.8B、BF16、请求长度32/96、每请求生成8个token、
两个请求slot、prefill预算32；每个独立进程预热2轮，正式测量3次。
两组allocated显存基线均为1548.600 MiB，活跃KV块峰值均为2，结束后都归还全部块。

| 后端 | 平均TTFT ms | 平均TPOT ms | Output tok/s | Decode tok/s | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| reference | 464.927 | 173.414 | 9.547 | 15.279 | 1590.768 |
| flash | 487.727 | 167.663 | 9.690 | 16.227 | 1589.326 |

平均Output吞吐相差约1.5%，但reference各轮为9.25–10.11 tok/s，
flash为8.70–10.52 tok/s，区间明显重叠。三组配对吞吐比约1.061、0.941、1.040，
存在一轮Flash更慢；这组短上下文数据不能证明稳定加速。
额外allocated峰值分别为42.168 MiB和40.727 MiB，差约1.441 MiB；
模型与预分配状态池占比较大，不能把局部Attention临时内存变化说成整机显存大幅下降。

两个后端各自跨轮生成稳定，但三个配对轮次中均有跨后端token差异。
请求1的8个生成token一致；请求0从第4个生成token开始分歧。
另做相同参考历史的teacher-forcing诊断，在首次实际生成分歧处，
参考logits的前两个候选分差为0，两个后端的最大logits差约0.3125，平均绝对差约0.04985。
这与BF16不同计算顺序改变并列候选排序相符，随后生成历史不同会继续扩大输出差异。
诊断也包含分块prefill中间轮次，那些采样结果不会追加成输出token，应分开解读。
该检查解释了本例的首次分歧，不替代更大范围的数值或语言质量验证。

完整结果保存在`artifacts/qwen35-benchmark-rtx3060-bf16/report.json`及`summary.md`。
对应目录另有`diagnose_logits.py`与`numerical-diagnostic.json`，诊断不参与性能计时。
另保留了较小工作负载的试运行结果`artifacts/qwen35-benchmark-smoke`，没有只选择最快轮次。
下一步应对prefill和decode分阶段做profiling，确定DeltaNet递推、LM Head、缓存复制及调度各自的占比。

本轮完整回归：93项测试全部通过，另已实际运行独立进程的双后端基准。

后续进展：第十八步已接入批量前向、张量并行与公共LLM入口，见[qwen35-batching-tp-llm.md](qwen35-batching-tp-llm.md)。前文逐请求/独立入口的限制描述的是当时版本；当前默认启用batching，旧基准数据仍按历史版本解释。
