# Qwen3.5 混合推理与周期性 KV 压缩

在仓库根目录使用 `.venv-qwen35-ref/bin/python`，环境初始化见 README。压缩和图回放均为可选项。示例采用单张 NVIDIA GPU，模型为本地稠密 Qwen3.5-0.8B。

```python
from nanovllm import LLM, SamplingParams

with LLM("models/Qwen3.5-0.8B-reference", max_model_len=16384,
         max_num_seqs=8, cache_budget_bytes=512*2**20,
         greedy=True, cuda_graph=True,
         compression=dict(keep=3072, recent=512, interval=1024, pool_width=7)) as llm:
    result = llm.generate([[17,392,828,72]*2048], SamplingParams(max_tokens=16))
    print(llm.cache_stats())
    print(llm.executor.states.meter.report())
    print(llm.generate_mtp("The capital of France is", max_tokens=12))
```

## 建议阅读顺序

1. [调度器](../nanovllm/engine/qwen35_scheduler.py)在本轮预算和下一次压缩边界中取较小值。请求被主动抢占时释放整个混合状态，重算从完整 token 序列及对应图文位置开始。容量采用保守准入，满载请求在队列等待，未添加显存压力自动抢占。
2. [模型状态](../nanovllm/models/qwen35.py)的 `num_tokens` 表示累计处理长度，`kv_length` 读取分页句柄的实际长度。逻辑长度用于输入切片与位置编码，图文位置还会叠加 MRoPE 偏移。FlashAttention 只读取物理有效长度。第 4096 个 token 处理完后保留 3072 个 KV，下一步纯文本 RoPE 位置为 4096，KV 下标为 3072。
3. [压缩策略](../nanovllm/engine/qwen35_compression.py)在每个 Full Attention 层取本段最后一个旋转后的 Q。批量读取所有 Full Attention 层，按 GQA 分组计算 FP32 注意力概率，组内平均，历史部分做宽 7 的邻域均值。各层各 KV 头选出 2560 个高分位置，按原顺序排列并保留最近 512 个位置。每新增 1024 个位置再触发。不同头可以保留不同 token，K 与 V 成对移动，K 不重复旋转。DeltaNet 的 conv 与 recurrent 状态继续按全长更新。这是最新 Query 的 SnapKV 风格变体。
4. [状态池](../nanovllm/engine/qwen35_cache.py)与[分页池](../nanovllm/layers/qwen35_paged_kv.py)先将压缩结果批量写入新页，整轮成功再发布并归还旧页。旧页在事务中不被覆盖，TP 失败可恢复元数据。每个请求预留最坏情况下的新旧页总量，触发间隔过短或上下文较短时可能得不偿失。回收页供池内复用，预分配显存仍归进程所有。
5. [CUDA Graph](../nanovllm/engine/qwen35_graph.py)支持单卡和[双卡 NCCL](qwen35-tp-graph.md) packed Flash Decode。按真实 batch size 懒捕获，最多缓存两个尺寸。每次回放前更新位置、块表、物理长度和线性状态，回放后重新绑定当前句柄。Embedding、采样、压缩与事务提交在图外。Prefill 走常规路径。
6. [FP8 加载](../nanovllm/models/qwen35_fp8.py)支持配置 `quantization_config.quant_method=fp8` 的文本二维块量化权重及 `weight_scale_inv`，默认块大小 128×128。按全局行列定位 scale，先分片再分段反量化，支持跨文件 scale 和非对齐 TP 边界。使用目标浮点精度计算。视觉、MTP 使用浮点权重。测试为合成 FP8 检查点和双进程 Gloo，尚无官方 FP8 全尺寸权重或双 GPU NCCL 数据。
7. [MTP](../nanovllm/engine/qwen35_mtp.py)提供独立单请求文本贪心原型。使用检查点 15 个 MTP 参数和共享词表。草稿头提出一个 token，目标模型并行验证当前 token 和候选，命中时可额外输出一个 token。拒绝时丢弃分支，从只读快照重算合法前缀。使用单独的连续状态，不与批调度、分页压缩、TP、图回放组合。实际短例 6 次接受，12 个输出 token 与普通贪心完全一致；另有强制拒绝测试。未证明加速。

## 复现实验

```bash
mkdir -p artifacts
curl -fL https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip -o artifacts/longbench.zip
.venv-qwen35-ref/bin/python scripts/eval_qwen35_compression.py --longbench artifacts/longbench.zip --keep 3072 --recent 512 --interval 1024 --length 8192 --output artifacts/compression-35-final.json
OMP_NUM_THREADS=1 .venv-qwen35-ref/bin/python -m unittest discover -s tests -q
```

脚本校验数据 SHA-256。RTX 3060，BF16，FlashAttention，未开启图回放。最大逻辑长度 16384，缓存预算 512 MiB（含双 bank 线性状态，不含模型和临时张量），每轮 prefill 预算 512。两条同时到达的合成请求，每条输入 8192、生成 16。每种模式预热后连续三轮取均值，先基线再压缩。TTFT 和 TPOT 含调度等待，吞吐只统计 decode 时间。

| 指标 | 基线 | 压缩 |
|---|---:|---:|
| TTFT (ms) | 2140.16 | 2208.47 |
| TPOT (ms) | 109.82 | 115.82 |
| Decode (token/s) | 32.36 | 30.49 |
| 已提交峰值块 | 66 | 26 |
| 含新旧页并存的峰值块 | 66 | 38 |
| 上述峰值块占用 (MiB) | 198 | 114 |
| KV 池预分配 (MiB) | 384 | 336 |
| PyTorch 峰值分配 (MiB) | 2015.57 | 2156.71 |
| 同预算实际活跃请求上限 | 2 | 4 |
| Needle 命中 | 3/3 | 2/3 |
| LongBench 英文段落检索命中 | 3/3 | 2/3 |

每轮共 10 次压缩，平均筛选与重排 25.62 ms，触发轮次的整批 KV 写入 8.35 ms。后者含同批常规写入。固定预算并发探测另用每条 8192 输入、2 输出，按规划上限实际提交并跑完。该上限不代表整张卡的最大服务并发。KV 页峰值下降 42.4%，但临时张量和预留的线性状态使 PyTorch 分配峰值上升，TPOT 上升约 5.5%。

Needle 使用 6040-token 合成输入、三个插入深度，每条触发两次。LongBench 取 passage_retrieval_en 按数据集长度排序最短的三条，实际输入 10281–10579 token，每条压缩七次。用输出数字匹配答案，样本小且使用自定义提示，不能外推至全量 LongBench。更激进的早期实验（保留 1024、间隔 512、无邻域平均）两项均从 3/3 降到 0/3。两轮的 Needle 长度不同。报告保留在本机 artifacts 目录，未将数据集纳入源码。
