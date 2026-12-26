# Qwen3.5 双卡 Decode CUDA Graph 与并发验证

## 执行过程

此前 rank 0 从 Sequence 读取是否处于 Prefill，远端 StepSequence 只有调度所需的精简字段。现在两端都使用本轮调度消息的 `is_prefill`。即便最后一个 Prefill 分块只有一个 token，也不能提前进入 Decode 图，否则两端的通信调用次序会不同。

1. [执行器](../nanovllm/engine/qwen35_executor.py)只为已有历史、每条请求各一步的 packed Flash Decode 选择图。Prefill、Embedding 和多模态特征注入在图外。
2. [DecodeGraphs](../nanovllm/engine/qwen35_graph.py)按实际批大小保留最多两张图，首次捕获先在侧流预热，TP 再在两个 rank 间同步。每层行并行的 all-reduce 在图内。TP 的 LM Head 和只向 rank 0 汇集词表的 gather 在图外，单卡保留原捕获范围。
3. 重放前刷新逻辑位置、物理长度、块表和各层卷积及递推状态。重放后绑定当前请求的历史句柄，压缩和状态提交仍沿用图外事务。一次失败也实际执行过重放，因此重放数可以增长，已提交压缩次数必须保持不变。
4. 关闭时两个 rank 均先清空图缓存，再销毁 NCCL 进程组。旧版协调端只关闭状态池，含 NCCL 的图仍持有通信资源，导致两个进程同时等待进程组销毁。

## 验证范围

- [小模型双卡测试](../tests/test_qwen35_tp_graph.py)使用相同权重分别运行 eager 和 Graph。覆盖 6+1 分块、双条和单条 Decode、故障注入、抢占重算、槽位复用与退出。第 2 个 Decode 步在图执行后让 rank 0 的压缩写页抛出异常，确认旧状态和压缩计数没有前进，再重试。输出 token 全部与无故障 eager 一致，两端重放计数均等于成功 Decode 步数加一次重试。
- 真实 Qwen3.5-0.8B、BF16、TP=2、Flash，在阶段一的 5-token 提示下与 HF 贪心输出 16/16 相同。两端各重放 15 次。Prefill 末位置和首次 Decode 对 HF 的 logits 最大绝对误差分别为 0.1875、0.15625，两个位置 Top-1 一致。
- 真实权重的另一组压缩恢复对照中两端各重放 7 次，累计提交 8 次压缩，抢占重算后输出一致。另测物理页 [0,1] → [2] → [0,1]。测试没有模拟 NCCL 进程崩溃。4B 本轮没有重跑 Graph，沿用[前一轮 eager 验证](qwen35-4b.md)。

## 并发验证方法

[容量探测脚本](../scripts/probe_qwen35_capacity.py)使用 0.8B BF16，输入 8192、输出 16，最大逻辑长度 16384，每轮 Prefill 上限 512，缓存块 256。两种配置均允许至多 512 个请求，若规划容量被此上限截断则拒绝报告。压缩使用最新 Query、独立逐层筛选、keep=3072、recent=512、interval=1024、pool_width=7、Triton 后端。

设规划容量为 N。每组同时提交 N+1 条请求，检查前 N 条连续完成 15 步满批 Decode，最后一条请求在前批释放后接替空闲槽。所有请求必须生成完整 16 个 token，结束时活跃槽、已用页均为零。每组连续重复两次。这是当前引擎在指定缓存预算和长度策略下的并发上限。引擎仍按最大请求长度预留容量，没有测试无预算限制的 OOM 边界或在线延迟约束下的并发。

本轮 GPU 有其他进程，计时不用于吞吐结论。按 70% 整卡占用目标自动规划时，未压缩与压缩启动时可用缓存预算分别为 14804.82、11690.20 MiB，测到 64、96 个槽。由于两次可用预算不同，这两项不用于计算提升比例。

| 配置 | 缓存预算 | 未压缩满批 | 压缩满批 | 提升 |
|---|---|---:|---:|---:|
| TP=2，开启 Graph | 每卡 256 MiB | 2 | 4 | 100% |
| TP=1，关闭 Graph | 单卡 12 GiB | 53 | 100 | 88.68% |

双卡两组每轮每个 rank 均重放 30 次，满批和最后排队的一条各 15 次。满批时两组在跑不同数量的请求，含暂存峰值分别为 66 和 62 块。简历的 42.42% 降幅来自[同样两条请求的独立对照](qwen35-paged-compression.md)，该对照关闭了 Graph，峰值为 66 和 38 块。两项实验不能混用分母。

## 复现

在项目根目录执行。HF 参考的生成方式见[阶段一](qwen35-phase1.md)。如需在公共接口启用双卡图，传入 `tensor_parallel_size=2, attention_backend="flash", use_paged_kv=True, cuda_graph=True`。多卡需要 NCCL。

```bash
export PYTHONPATH=$PWD OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0,1
p=.venv-qwen35-ref/bin/python
d=artifacts/graph-new
mkdir -p "$d"
"$p" scripts/verify_qwen35_tp.py --tp 2 --graph --compression-backend triton \
  --reference artifacts/qwen35-reference-bf16-mixed > "$d/verify.json"
for mode in base triton; do
  opt=()
  if [ "$mode" = triton ]; then opt=(--compressed); fi
  "$p" scripts/probe_qwen35_capacity.py --tp 2 --graph --budget-mib 256 \
    "${opt[@]}" --output "$d/dual-$mode.json"
  CUDA_VISIBLE_DEVICES=1 "$p" scripts/probe_qwen35_capacity.py --budget-mib 12288 \
    "${opt[@]}" --output "$d/single-$mode.json"
done
"$p" -m unittest discover -s tests -v
```

独占环境下另可使用 `scripts/benchmark_qwen35_dual.py --tp 2 --modes base triton --graph --output artifacts/graph-timing` 检查每轮各 rank 的 15 次重放，并记录计时分布。

本机记录位于 `artifacts/round3/`。dual-{base,triton}.json 为双卡 Graph 容量测试，fixed-{base,triton}.json 为单卡固定预算，base.json 和 triton.json 为自动预算。graph-smoke.json 另用两条 8192+16 请求核对压缩组，正式记录轮有 10 次压缩、38 个峰值块，每个 rank 重放 15 次。该轮只做功能检查。
