# Qwen3.5-4B 双卡验证

## 模型与对照

本机使用 Qwen/Qwen3.5-4B，ModelScope 权重修订 `fcb1a040bb418b0b8add6f6f6c475386abc2cb97`。已逐文件核对仓库清单中的 SHA-256。两个 safetensors 分片依次为

```text
26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61
cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188
```

文本骨干隐藏维度 2560，24 层 Gated DeltaNet、8 层 Full Attention。后者有 16 个 Query 头和 4 个 KV 头，头维度 256。线性注意力有 16 个 Key 头、32 个 Value 头，头维度各为 128。两条路径的头均能在 TP=2 下均分。沿用现有 Dense 加载和执行代码。

```bash
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4
p=.venv-qwen35-ref/bin/python
m=models/Qwen3.5-4B-reference
$p scripts/qwen35_reference.py --model "$m" --dtype bfloat16 --preserve-linear-fp32 \
  --revision modelscope:fcb1a040bb418b0b8add6f6f6c475386abc2cb97 --output artifacts/hf4-new
for tp in 1 2; do
  $p scripts/verify_qwen35_tp.py --model "$m" --tp "$tp" \
    --reference artifacts/hf4-new --compression-backend triton
done
$p scripts/benchmark_qwen35_dual.py --model "$m" --utilization 0.7 --tp 2 \
  --modes base triton --output artifacts/dual-4b-new
```

使用 Transformers 5.3.0 整段输入和单步续算作为参考，保留线性层 A_log 和门控归一化的 FP32 参数。HF 自身在使用 Torch 回退实现时，将 5 个 token 分成 2+3 续算，末位置 logits 相对整段最大绝对误差 9.78125，Top-1 不同。因此不用这一分块结果作正确性标准。自研引擎每轮最多处理 2 个 Prefill token。

| Flash 路径 | 贪心输出一致 | Prefill 最大 / 平均绝对误差 | 首步 Decode 最大 / 平均绝对误差 |
|---|---:|---:|---:|
| TP=1 | 16/16 | 0.107422 / 0.018328 | 0.125 / 0.014548 |
| TP=2 | 16/16 | 0.125000 / 0.017463 | 0.125 / 0.016324 |

单一提示为 The capital of France is。两个位置的 Top-1 均与 HF 相同。单卡和双卡还分别测试了压缩中断后恢复、抢占重算与页复用，观察到原页 [0,1] 压缩到 [2]，下一请求重新取到 [0,1]。这些结果不涵盖 4B 图像、FP8、MTP 或长文本问答质量。

## 双卡 8K 对照

两张 RTX 4090 D，BF16 packed Flash，关闭 Graph。输入和计时方式沿用[0.8B 双卡基准](qwen35-paged-compression.md)，2 条 8192+16 请求，keep=3072、recent=512、interval=1024。每配置预热 3 轮，正式 10 轮。4B 使用 70% 整卡显存规划目标，最多预留 8 个请求。两种配置都达到这个配置上限，不能推断整卡最大并发。模型规模与预算不同，不把与 0.8B 的差异全归因于参数量。

| 指标，均值 / P50 / P95 | 未压缩 | Triton 压缩 |
|---|---:|---:|
| TTFT，ms | 2219.11 / 2219.70 / 2222.34 | 2203.96 / 2203.78 / 2206.27 |
| TPOT 和 ITL，ms | 67.34 / 67.44 / 67.63 | 67.13 / 67.04 / 67.58 |
| Prefill，token/s | 5539.54 / 5538.28 / 5552.45 | 5577.85 / 5578.64 / 5582.20 |
| Decode，token/s | 110.96 / 110.91 / 113.11 | 110.12 / 110.95 / 111.50 |
| 全程输出，token/s | 9.91 / 9.91 / 9.93 | 9.97 / 9.97 / 9.98 |

289 次采样未观察到外部计算进程。各轮输出 token 在这个重复序列上完全一致，压缩组每轮共触发 10 次，rank 0 批量压缩发布累计平均 3.26 ms。相对未压缩，TPOT 均值下降 0.31%，Decode 吞吐均值下降 0.76%，无法据此声称解码加速。

- 每卡权重 4011.09 MiB，线性池 396 MiB。两组都预留 8 个槽，所以线性池大小保持不变。
- 每卡 KV 预分配从 2048 降至 896 MiB。每卡 PyTorch allocated 峰值从 6616.10 降至 5479.60 MiB，下降 17.18%。该峰值不含驱动和部分通信开销。
- 每个逻辑块在每卡各占 4 MiB。双卡合计含暂存的 KV 峰值从 66 块、528 MiB 降至 38 块、304 MiB，下降 42.42%。仅统计已提交页时从 66 块降至 26 块。

本机核对记录在 `artifacts/resume/hf4/` 和 `artifacts/resume/verify4-{1,2}.log`。性能记录与监控在 `artifacts/resume/perf4/`。脚本默认拒绝覆盖已有输出目录。
