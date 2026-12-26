# 第三课：建立官方文本模型的数值基线

## 本步产物

本步已实际运行官方 Qwen3.5-0.8B 文本模型，还没有把 Qwen3.5 接入 nano-vllm 引擎。

- `scripts/setup_qwen35_reference.sh`：建立参考环境。
- `scripts/qwen35_reference.py`：加载文本权重，保存隐藏状态、logits、缓存快照和误差指标。
- `scripts/qwen35-reference-requirements.txt`：参考环境版本入口。
- `scripts/qwen35-reference-environment.txt`：本次参考环境安装的完整依赖版本快照。
- `tests/test_qwen35_reference.py`：使用小规模随机模型检查名称映射、权重共享、缓存快照及逐 token 执行。
- `models/Qwen3.5-0.8B-reference/`：已下载的固定修订检查点，约 1.7 GB 权重文件；包含视觉/MTP权重，但本步只加载文本模型。
- `artifacts/qwen35-reference-fp32/`：推荐用于后续实现对齐的 FP32 基线。
- `artifacts/qwen35-reference/`：第一次 BF16 实测基线。
- `artifacts/qwen35-reference-bf16-repeat/`：最终脚本的 BF16 重复运行结果。

模型和产物目录均已忽略，不提交到 Git。没有升级原 nano-vllm 的 Transformers 或修改其 uv.lock。

## 环境

参考环境为 `.venv-qwen35-ref`，使用 Transformers 5.3.0。通过 `.pth` 复用原 `.venv` 的 PyTorch 2.8.0+cu128 和 CUDA 相关包，新环境自己的 Transformers 等依赖具有更高导入优先级。这不是完全自包含的环境，移除原 `.venv` 后需要重新配置。

原环境仍使用 Transformers 4.57.6。参考模型使用 eager Attention 与 PyTorch 版线性注意力回退，没有安装 FLA 或 causal-conv1d 优化包，没有启用 CUDA Graph，也没有使用 nano-vllm 的算子。

## 重现命令

```bash
bash scripts/setup_qwen35_reference.sh

# 首次在新机器运行时添加 --download，会下载固定修订的完整检查点。
# 输出目录必须不存在，工具不会覆盖此前结果。
.venv-qwen35-ref/bin/python scripts/qwen35_reference.py \
  --download --dtype float32 --output artifacts/my-qwen35-reference-fp32

.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_reference.py' -v
```

固定修订为 `2fc06364715b967f1860aea9cf38778875588b17`。脚本默认从本地读取该检查点，普通运行不会联网；`--download` 才会下载。metadata 中记录的 revision 是调用参数，因此如手动替换本地文件，不能只凭这个字段声称权重版本仍相同。

## 模型怎样加载

使用官方 `Qwen3_5ForCausalLM` 和完整检查点中的 `text_config`。显式将权重名称前缀：

```text
model.language_model.layers... → model.layers...
```

视觉和 MTP 不属于纯文本模型。检查点的 320 个文本张量成功加载，没有 missing/mismatched/unexpected 权重；词表输出与输入嵌入共享权重。

## 保存了什么

输入固定为普通文本 `The capital of France is`，不是聊天模板；编码后长度为 5。生成使用 greedy，即 `do_sample=False`，最多生成 16 个 token。

`reference.safetensors` 内含：

- `input_ids`：确切输入 token，后续优先用它对齐，避免模板变化。
- `hidden_states.0` 至 `hidden_states.24`：25 个边界张量。其语义遵循本版本 Transformers：嵌入输出、Decoder 层边界以及最终归一化结果；不是每个子算子的输出。
- `prefill_logits`：完整输入的词表分数。
- `decode_input_ids` / `decode_logits`：接续一个生成 token 的输入与输出。
- `recompute_last_logits`：把 prompt 和这个 token 合起来重算的末尾输出。
- `tokenwise_last_logits`：从空状态逐个输入 prompt token 后的末尾输出。
- `chunked_last_logits`：将 prompt 拆两段执行的末尾输出，仅作为诊断数据。
- `cache.prefill.*` / `cache.decode.*`：各层 KV、卷积和循环状态的 CPU 快照。使用 clone 保留数值，后续 decode 不会改写旧快照。
- `generated_ids`：生成结果。

`metadata.json` 记录配置哈希、版本、GPU、精度、实际后端函数、逐项误差及峰值张量显存等。脚本检查输出为有限数值，但不会把所有误差自动标为通过。

## 实测结果与限制

RTX 3060，关闭 TF32，默认 5-token 输入：

| 比较 | BF16 最大绝对误差 | FP32 最大绝对误差 | 末尾最高分 token 是否相同 |
| --- | ---: | ---: | --- |
| 缓存 Decode vs 完整重算 | 0.1875 | 约 9.54e-6 | 两种精度均相同 |
| 逐 token vs 整段 Prefill | 0.1875 | 约 1.24e-5 | 两种精度均相同 |
| 两段 Prefill vs 整段 Prefill | 8.6875 | 约 8.73 | 两种精度均不同 |

BF16 误差需要结合 FP32 对照解释，不能将 0.1875 当成后续任何算子都通用的容限。最高分 token 相同，也不能单独证明全部数值正确。

**本版本的多 token 续段不应作为正确性参考。** 检查 Transformers 5.3.0 的 `Qwen3_5GatedDeltaNet.forward` 可见：只有历史状态存在且当前长度为 1 时才走续接路径；长度大于 1 时重建卷积状态，并用 `initial_state=None` 调用 chunk 计算。这解释了两段 Prefill 的明显差异。单独的 chunk 算子能否接受 initial_state 与完整模型 forward 是否正确传递它，是两件事。

本步不修改官方实现以掩盖差异。后续自己实现分块 Prefill 时，应以整段 Prefill、逐 token 执行和独立状态接续测试共同验证。

短输入实测峰值 PyTorch 张量分配约为 BF16 1561 MiB、FP32 2984 MiB。这包含本脚本保留的输出，不是 KV 池容量、显卡总占用或 Serving 性能基准。

下一步先实现可独立对齐的基础算子，例如 Qwen3.5 RMSNorm；完成小模块后再逐步组合新的 Decoder。

参考实现：

- https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py
