# FP8 分片加载与验证

原路径逐参数打开文件，逐元素索引 scale。在两个 rank 分别加载同一矩阵时，先按张量并行规则定位本地行列，再反量化，避免为远端分片生成 FP32 临时矩阵。

- `load_fp8` 用 ExitStack 管理所有分片文件，权重与 scale 可在不同文件中。加载结束或异常退出都会释放文件句柄。
- `local_slice` 返回本地权重和全局行列号。合并 QKV 分别切三段，因此行号可能不连续。输出投影按列切分。
- `dequant` 每次处理至多 512 行。完整列块沿末维广播 scale，非对齐列走逐列索引，计算后直接转到目标类型。每个 scale 均按原矩阵的坐标查找。
- 加载后的推理使用 BF16。这里验证的是 FP8 权重兼容性，没有使用 FP8 GEMM。

## 重现

从仓库根目录执行。首次转换需要新的输出目录，后续验证去掉 `--convert-from`。使用本地 Qwen3.5-0.8B 的文本参数生成 E4M3、128×128 分块检查点，保留嵌入、卷积和归一化参数。脚本只针对该转换格式，未验证官方 FP8 或视觉分支。

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 PYTHONPATH=$PWD
.venv-qwen35-ref/bin/python scripts/verify_qwen35_fp8.py \
  --convert-from models/Qwen3.5-0.8B-reference --checkpoint models/q35-fp8-local
```

先独立展开完整 scale，再切分对照模型。每个 rank 均加载 320 个参数，其中 186 个为 FP8，两个 rank 的全部参数与对照逐元素相同。两个固定 token 输入各输出 8 个 token，TP=1 和 TP=2 的结果一致。额外单测覆盖 514 个非连续行、非整块列和分块边界。

| CPU 加载每 rank 耗时，4 次算术平均 | 原路径 | 优化后 |
|---|---:|---:|
| rank 0 | 554.28 ms | 265.77 ms |
| rank 1 | 587.10 ms | 264.82 ms |

计时仅覆盖同一进程反复调用 `load_fp8`，两个 rank 顺序测量。文件页缓存可能已热，未包含模型构造、NCCL 或传往 GPU 的时间。原始记录在 `artifacts/resume/fp8-{before,after}.log`。可用父提交内的加载器配合当前验证脚本和 `--cpu-only` 重测原路径。
