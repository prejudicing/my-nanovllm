# 第二阶段第一步：按实际显存规划混合缓存

本步解决启动时给 KV 池和线性状态池多少空间的问题。默认仍按请求上限预留，显式字节预算保持原行为。自动预算是可选项。三种方式共用原来的容量算法，便于分别检查预算和分配结果。

## 使用方式

```python
from nanovllm import LLM

if __name__ == "__main__":
    with LLM("models/Qwen3.5-0.8B-reference", tensor_parallel_size=2,
             enable_multimodal=False, max_num_seqs=8, max_model_len=16384,
             gpu_memory_utilization=0.80) as llm:
        print(llm.cache_stats())
        print(llm.memory_stats())
```

- `gpu_memory_utilization` 在 0 和 1 之间，表示规划时的整卡占用目标。只支持 CUDA 分页池，双卡使用 NCCL。与 `cache_budget_bytes` 互斥，后者按每卡字节计算。两个参数均省略时不主动探测。
- 先加载文本、可选视觉权重并合并投影。TP 先做一次小 all-reduce 初始化通信缓冲，再同步、读每卡 `mem_get_info`，通过 all-gather 对齐快照。每卡预算为 `floor(total × utilization) − (total − free)`，取所有卡的最小值。已用量包括其他进程和 PyTorch 尚未归还的保留显存。低于一条请求所需容量时拒绝启动。
- 每个请求占两份卷积与循环状态，再加 KV 块。未压缩按最大逻辑长度向上取整。压缩时要同时容纳触发前的旧页和紧凑写入的新页，以便失败回滚。最终容量取预算整除每请求字节数和 max_requests 中较小的一项。
- `cache_stats()` 中 `gpu_memory_at_plan` 按 rank 列出 [free, total] 字节，`budget_bytes` 是统一上限，`planned_cache_bytes` 是实际规划值。单卡实测目标 0.14 时得到 1318.415 MiB 预算，每请求 229.6875 MiB，分配 5 个 slot 共 1148.4375 MiB。TP=2 压缩、目标 0.80 时返回每卡 16236.6 MiB 预算，受 max_requests=8 限制，每卡只规划 486.75 MiB。这些比例用于测试分支。
- `memory_stats(reset_peak=True)` 同步各 rank 并重置本进程对应设备的 PyTorch 峰值。在工作负载结束后用 `memory_stats()` 读取。该接口经 Pipe 逐卡取数，不能放进逐 token 计时循环。参数字节数对共享权重去重，未包含缓冲区。allocated、reserved、驱动层已用量互有重叠，不能相加。
- 快照只在启动时采集，外部进程可在采样后继续分配。运行中的激活、Graph 私有空间和压缩工作区仍需要余量。当前没有在线扩缩池或显存压力自动抢占。

## 性能与显存复现

在项目根目录执行。每项独立进程，输出文件必须不存在。固定预算两卡合计 512 MiB。两个请求同时到达，每条由 [17, 392, 828, 72] 重复至 8192 token，生成 16，BF16、Flash、packed、贪心、关闭 Graph，最大逻辑长度 16384，Prefill 预算 512。压缩配置为 keep=3072、recent=512、interval=1024、pool_width=7。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0,1
p=.venv-qwen35-ref/bin/python
d=artifacts/phase2-repeat
for tp in 1 2; do
  $p scripts/profile_qwen35_memory.py --tp "$tp" --output "$d/tp$tp-base.json"
  $p scripts/profile_qwen35_memory.py --tp "$tp" --compressed --output "$d/tp$tp-compressed.json"
done
$p scripts/profile_qwen35_memory.py --tp 1 --utilization 0.14 --output "$d/auto.json"
$p scripts/profile_qwen35_memory.py --tp 2 --utilization 0.80 --compressed --output "$d/auto-tp2.json"
$p -m unittest discover -s tests -v
```

每组两次完整预热、五次测量。TTFT 和 TPOT 先按请求平均，分位数按五次试验均值线性插值。吞吐按对应阶段的 token 数除以阶段耗时。Prefill 优先会导致第一个请求生成首 token 后等待第二个请求，因此 TPOT 包含等待时间。样本仅用于建立基线，P95 不能代表生产尾延迟。合成重复输入不衡量检索质量。

## 单卡实测

| 指标 | 未压缩 | 压缩 |
| --- | ---: | ---: |
| TTFT 均值 / P50 / P95，ms | 643.91 / 644.74 / 645.90 | 638.39 / 638.13 / 639.34 |
| TPOT 均值 / P50 / P95，ms | 25.32 / 25.29 / 25.46 | 25.20 / 25.17 / 25.36 |
| Prefill 吞吐，token/s | 19123.58 | 19279.71 |
| Decode 吞吐，token/s | 180.94 | 181.41 |
| 固定预算 slot 上限 | 2 | 4 |
| 提交后峰值块数 | 66 | 26 |
| 含暂存峰值块数 | 66 | 38 |
| 文本参数，MiB | 1435.08 | 1435.08 |
| 线性双缓冲池，MiB | 75.375 | 150.75 |
| KV 预分配，MiB | 384 | 336 |
| 预热后 allocated，MiB | 1924.16 | 1951.16 |
| 运行时最大增量，MiB | 91.41 | 206.49 |
| PyTorch allocated 峰值，MiB | 2015.57 | 2157.65 |

每块 3 MiB，包含暂存的占用从 198 降至 114 MiB。KV 池少了 48 MiB，而为新增两个 slot 分配的线性池多出 75.375 MiB。实测稳态增加 27.00 MiB，运行时增量另增加 115.08 MiB，合计解释 allocated 峰值增加的 142.08 MiB。独立诊断轮中，rank 0 单次选取与打包相对调用入口最多新增 142.17 MiB，包含返回张量，未包含写页。该数与运行时增量重叠。每轮共 10 次压缩，累计选择和打包平均 6.17 ms，压缩批次写页平均 1.38 ms。

修改前在 ccfc818 上运行原脚本，单卡未压缩与压缩 TPOT 分别为 25.56 / 25.46 ms，峰值 2015.6 / 2156.7 MiB。修改后以相同原脚本复测，TPOT 为 25.49 / 25.56 ms，峰值仍为 2015.6 / 2156.7 MiB，两次都实际填满 2 / 4 个 slot。原脚本预热 3 个输出 token 一次，新脚本预热 16 个两次。小幅差异不能归因为优化。相同测量脚本下，未压缩自动预算 0.14 的 TPOT 为 25.36 ms，固定预算为 25.32 ms。自动预算只改变启动配置，本步未优化前向内核。

```bash
CUDA_VISIBLE_DEVICES=0 $p scripts/eval_qwen35_compression.py --length 8192 --keep 3072 --recent 512 --interval 1024 --pool-width 7 --trials 5 --samples 0 --output "$d/before.json"
```

## 双卡与回归

固定预算 256 MiB/卡。TP=2 实际启动两个 NCCL 进程，以下各列单位 MiB，使用每个进程自己的 PyTorch 计数器。

| 配置 | rank | 参数 | 线性池 | KV 池 | 预热后 allocated | allocated 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 未压缩 | 0 | 717.60 | 37.69 | 192 | 964.12 | 1012.17 |
| 未压缩 | 1 | 717.60 | 37.69 | 192 | 964.12 | 1012.17 |
| 压缩 | 0 | 717.60 | 75.38 | 168 | 978.12 | 1083.97 |
| 压缩 | 1 | 717.60 | 75.38 | 168 | 978.12 | 1083.74 |

TP=2 的 rank 0 单次选取与打包最大增量 72.09 MiB。初次未压缩运行前 GPU 1 已使用 8210 MiB、利用率 92%，因此不采用该次双卡时间作吞吐对比。单卡实验只在 GPU 0 计算。原始数据在本机 `artifacts/phase2/`，包含每轮请求时间戳、分步记录、各卡快照、命令和环境。

回归通过 138/138，未跳过。新增四项覆盖最小预算选择、非法配置、容量取整与真实双卡视觉权重不对称。后续优先在相同 slot 数下单独测压缩工作区，并验证按需分配对排队与重算的影响。
