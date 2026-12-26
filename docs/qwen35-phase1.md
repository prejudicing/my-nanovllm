# Qwen3.5 第一阶段技术审查与复验

审查起点为 `feature/qwen35-hybrid` 的 `23f3b1c`。README 和路线图记录了不同开发时期的状态。以下按入口、执行路径和测试区分实现范围。此次只检查稠密 0.8B 和现有小模型，未做性能排名。

## 已接通的执行路径

| 模块 | 源码与边界 |
| --- | --- |
| 请求入口 | `llm.py` 读取本地配置分流，Qwen3 仍走原引擎。Qwen3.5 的公共入口默认分页、packed、2048 长度，CUDA 半精度默认 Flash。直接构造 `Qwen35Engine` 的默认值不同。 |
| 混合骨干 | `models/qwen35.py`、`qwen35_packed.py` 逐层按 layer_types 分派。实测配置每四层有一层 Full Attention，18 层管理卷积及循环状态，6 层保存 KV。packed 路径用累计长度取每条请求末 token 的 logits，保留逐条和补齐路径对照。 |
| 调度与缓存 | `qwen35_scheduler.py` 形成计划，executor 暂存前向结果并采样，`qwen35_cache.py` 写非活跃 bank 和分页后缀，再发布新状态，最后 scheduler 推进请求。取消及显式抢占释放页和 slot，重算从完整 token 历史开始。 |
| 分页和压缩 | `qwen35_packed_attention.py` 分别读本轮与历史并按 LSE 合并。位置基于逻辑长度，块表基于物理长度。每个全注意力层、每个 KV 头独立按末 Query 评分，跨对应 GQA 头平均，池化后选 Top-K，按原顺序拼接最近窗口。新页写成功才归还旧页。 |
| 多模态 | 静态图片处理、视觉编码、占位嵌入和三轴位置已接入。worker 接收本轮视觉特征和位置，随后按 rope_delta 续算。视频、DeepStack 和量化视觉权重未覆盖。 |
| TP | `qwen35_tp.py` 切分注意力头、卷积、MLP，行并行投影做 all-reduce。词表并行最终 gather 到 rank 0 采样。0.8B 有 8 个 Q 头和 2 个 KV 头，TP=2 每卡只有 1 个 KV 头。 |

## 原型和正确性风险

1. **回滚统计**。原先 `CompressionMeter.measure` 在选取完成时就增加次数和删除量。写页失败时重试会重复计数。本次改为整批写页成功后记账，TP 快照也保存这两个值。选择耗时仍包括已完成的失败尝试，写页计时只包括成功返回的批次，块峰值包括临时预留。
2. **跨进程异常**。`qwen35_distributed.py` 快照保存映射和 bank 编号，依赖旧页与旧 bank 保持只读。不要直接把压缩改成原地覆盖。若某 rank 在进入集合通信前失败，另一端可能等到超时。写页异常的恢复测试不能覆盖进程崩溃或 NCCL 中断。
3. **调度**。等待队列优先，长 Prefill 可推迟运行中的 Decode。抢占后分块边界可能改变，低精度误差会影响接近并列的 Top-K。运行中请求的重算也要对比压缩后的 token 和页表。当前没有显存压力驱动的自动抢占。
4. **原型**。Graph 限单卡 packed Flash Decode，按精确 batch 大小最多缓存两份。FP8 先按本地行列映射切分再分块反量化，未验证大模型真实 FP8 文件。MTP 使用单请求贪心、函数式父状态和拒绝后重算，未接入分页批调度。不能从拒绝分支测试推断接受率或加速比。
5. **评测**。`scripts/eval_qwen35_compression.py` 固定 512 MiB 与两条吞吐请求，另行测规划容量。检索用答案数字在提取数字中的占比，不能等同完整 LongBench。未验证不同并发、长上下文、多卡峰值与尾延迟。压缩关闭时保留现有基线。

## 性能排查顺序

- 先记录每卡空闲量、模型加载峰值和预分配。BF16 每 token 的全层 KV 为 6 × 2 × 2 × 256 × 2 = 12 KiB，每个 256-token 块 3 MiB。TP=2 每卡减半。线性池另算。规划器按每请求最大长度或压缩触发前与新页同时存在的上界预留，归还物理块只会增加池内可用量。
- `Compression.select` 对每条触发请求读取历史页、拼接完整 KV，并将 K 转 FP32 评分，再 gather 和写新页。先分别测读取、评分、选取、写回和临时分配，再研究分块评分与跨请求合并。当前只有末 Query，无多 Query 观察窗、强制 sink 或自适应预算。质量对照需固定输入和生成参数。
- `qwen35_packed_delta.py` 的 Triton 程序按请求和头并行，内部沿 token 串行递推。先分析短 Decode 和长 Prefill 的内核时间及寄存器压力。每轮还存在 Python 页表构造、采样转列表、Pipe 多轮确认、逐层通信和全词表 gather。PHB 拓扑下应测通信占比后再判断双卡收益。
- 普通 TP 加载时每个进程先在 CPU 构造完整模型再切分。FP8 仍读取源张量并产生本地 FP32 临时量。应分开测主机内存、卡上稳态权重及加载峰值。上述均为源码定位，尚无本机优化前后性能数据。

## 服务器与复现

2026-12-26，Rocky Linux 9.7，双 RTX 4090 D，每卡 24,564 MiB，计算能力 8.9。驱动 590.48.01 报告最高 CUDA 13.1，系统 `/usr/local/cuda/bin/nvcc` 为 12.4.131，PyTorch 使用 wheel 自带的 CUDA 12.8。拓扑 PHB，同 NUMA 0，P2P 读查询为 CNS，PyTorch peer access 为 false。启动时 GPU 0/1 已用 23,196/8,210 MiB，随后 GPU 0 的任务自行结束。共享负载下只做正确性检查。

系统 Python 3.9.25 不满足要求。使用 uv 0.10.11 管理的 Python 3.12.13。开发环境锁定 Transformers 4.57.6，参考环境通过 .pth 复用开发环境的 Torch 和 CUDA，覆盖 Transformers 为 5.3.0。运行测试前保留两个环境。GitHub、PyPI 可访问，Hugging Face 从服务器直连被重置。下方为网络可用时的标准安装方式。

```bash
uv sync --frozen --python 3.12
bash scripts/setup_qwen35_reference.sh
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH="$PWD"
P=.venv-qwen35-ref/bin/python
# 首次在可直连 HF 的机器加 --download。本机使用已核验的本地文件。
$P scripts/qwen35_reference.py --dtype float32 --output artifacts/qwen35-reference-fp32
$P scripts/qwen35_reference.py --dtype bfloat16 --preserve-linear-fp32 --output artifacts/qwen35-reference-bf16-mixed
$P -m unittest discover -s tests -v
$P scripts/run_qwen35_multimodal.py --attention-backend flash --output artifacts/red-flash
for backend in reference flash; do
  for tp in 1 2; do
    $P scripts/verify_qwen35_tp.py --tp "$tp" --backend "$backend" \
      --reference artifacts/qwen35-reference-bf16-mixed
  done
done
```

参考脚本和图片脚本拒绝覆盖已有结果。重复验证可直接复用已生成的基线。若重新生成，在新工作目录中使用相同相对路径，测试会按这些路径寻找基线。

本机权重来自 [ModelScope Qwen 官方仓库](https://modelscope.cn/models/Qwen/Qwen3.5-0.8B/files)，文件修订 `05f056712f8c582c8708395156518d963b46fb29`。权重 1,746,942,600 字节，SHA-256 为 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`，与 [HF 目标修订](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors-00001-of-00001.safetensors) 一致。共 320 个语言、153 个视觉、15 个 MTP 张量。其余文件按 ModelScope 文件清单校验，未逐一核对 HF。下列命令可在空目录中按本机使用的修订获取必要文件。

```bash
mkdir -p models/Qwen3.5-0.8B-reference
(
  set -e
  cd models/Qwen3.5-0.8B-reference
  url=https://modelscope.cn/models/Qwen/Qwen3.5-0.8B/resolve
  for name in config.json merges.txt model.safetensors-00001-of-00001.safetensors model.safetensors.index.json preprocessor_config.json tokenizer.json vocab.json; do
    curl -fSL --retry 3 "$url/05f056712f8c582c8708395156518d963b46fb29/$name" -o "$name"
  done
  for name in chat_template.jinja tokenizer_config.json video_preprocessor_config.json; do
    curl -fSL --retry 3 "$url/c62d4afcf135a7464a3e6743ee9454a6997291a1/$name" -o "$name"
  done
  echo '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696  model.safetensors-00001-of-00001.safetensors' | sha256sum -c -
)
```

## 验收判据

- HF 基线使用 `The capital of France is` 的 5 个 token，贪心生成 16 个 token。BF16 保留线性层 A_log 与门控 Norm 的 FP32 参数。引擎每轮最多 2 个 Prefill token，与 HF 整段末位置、首次 Decode 的全词表 logits 比较。记录绝对误差和 Top-1，要求生成序列完全一致。数值误差未设跨模型统一阈值。
- 复现了 [参考实现已记录的续算问题](qwen35-reference.md)。HF 5.3.0 在已有缓存且新段长度大于 1 时，线性注意力回退路径未使用已有 recurrent state。切分为 2+3 后，末位置对整段的最大绝对误差 FP32 为 8.73014、BF16 为 8.75，Top-1 均不同。FP32 逐 token 对整段最大误差约 1.24e-5，Top-1 一致。因此使用整段和单步续算作为对照。
- 故障用例先生成无故障对照，再在 6+6 的压缩边界令协调端写页失败。检查状态对象、用块数、slot 和计数未改变，重试后逻辑长度 12、物理长度 8。再完成 Prefill 和一次 Decode，显式抢占并重算，要求恢复后的 5 个 token 与无故障路径一致，结束时页与 slot 清零。单卡及两进程均运行。另用原提交源码运行新增计数断言，观察到错误的 (1, 256)，修复后失败时为 (0, 0)，成功重试后为 (1, 256)。
- 页复用用例设置 3 页、单 slot，输入 384，首轮 320。压缩前占两页，压缩后逻辑长度 384、物理长度 128，只占一张新页。取消后再提交另一条 320-token 请求，核对取得的物理页号。验证的是协调端块表和实际分配顺序，未独立导出 worker 页表。

## 实测结果

开发环境实装 Torch 2.8.0+cu128、Triton 3.4.0、FlashAttention 2.8.3.post2，NCCL 2.27.3。因源站下载缓慢，用 uv export 的哈希校验镜像依赖，Torch 由锁定地址分段下载合并，SHA-256 与 uv.lock 一致，FlashAttention 和项目通过 uv sync --offline --frozen --no-install-package torch --inexact 安装。uv pip check 检查 44 个包通过。Torch 的安装来源记录为本地 wheel，重新执行标准同步可能再下载。最终环境重建的两套官方基线各自与初次生成文件的 SHA-256 相同。

完整回归 **134/134 通过，0 跳过**，含原有 132 项和新增 Gloo、NCCL 压缩恢复测试。单卡红色样图含 64 个视觉 token，位置偏移 −56，两个后端均回答 Red。另有真实图片 FP32 Prefill 和 Decode 对照测试通过。

| 后端 | TP | HF 贪心一致 | Prefill 最大绝对误差 | Prefill 平均绝对误差 | Decode 最大绝对误差 | Decode 平均绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 1 | 16/16 | 0.187500 | 0.031833 | 0.140625 | 0.025372 |
| reference | 2 | 16/16 | 0.187500 | 0.026664 | 0.158203 | 0.030999 |
| flash | 1 | 16/16 | 0.187500 | 0.032700 | 0.164062 | 0.031545 |
| flash | 2 | 16/16 | 0.187500 | 0.026053 | 0.156250 | 0.028873 |

四组在两个比较位置的 Top-1 均相同。压缩故障重试与抢占用例的输出均为 [314, 9338, 369, 760, 6511]，每组含对照和重算共提交 8 次压缩。跨页测试均观察到 [0, 1] → [2]，下一请求复用 [0, 1]。本机原始结果在 `artifacts/phase1-results.json`，回归日志在 `artifacts/regression.log`，图片报告在 `artifacts/red-flash/report.json`，不提交权重、环境和实验目录。

这只能证明所测输入和故障点通过。尚未验证多卡 Graph、NCCL 进程失联恢复、真实 FP8 大模型、长上下文检索质量和高并发稳定性。下一步先在空闲 GPU 上重复测量未压缩与压缩基线，分别记录各 rank 的常驻权重、预分配、活跃页、临时峰值，再决定缓存规划策略。
