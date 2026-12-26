# 第四课：Qwen3.5 的两种 RMSNorm

实现文件：`nanovllm/layers/qwen35_norm.py`。

本步只添加独立算子，不替换原 Qwen3 层，也没有将 Qwen3.5 接入 ModelRunner。先用普通 PyTorch 运算建立数值正确性，暂不加 torch.compile、Triton 或残差融合。

## 1. 普通 RMSNorm：缩放参数是偏移量

原 Qwen3 RMSNorm 的主要计算为：

```text
normalized = x / sqrt(mean(x²) + eps)
output = normalized × weight
```

Qwen3.5 的 `Qwen35RMSNorm` 为：

```text
normalized = x / sqrt(mean(x²) + eps)
output = normalized × (1 + weight)
```

权重保留检查点里的原值，不在加载时额外加 1。forward 中的 `1 + weight` 才是实际缩放。

因此初始化使用全零权重：`weight=0` 时缩放为 1，不是输出全零。它用于 Decoder 的输入/后注意力归一化、Full Attention 的 Q/K 归一化及文本模型最终归一化。

计算顺序：输入转 FP32 → 均方归一化 → 乘 FP32 的 `(1 + weight)` → 最后转回输入精度。不能先把归一化结果转成 BF16 再缩放，否则可能引入不同的舍入误差。

## 2. 门控 RMSNorm：先归一化，再乘门控

`Qwen35RMSNormGated` 用于 Gated DeltaNet 输出路径：

```text
normalized = x / sqrt(mean(x²) + eps)
output = normalized × weight × SiLU(gate)
```

这里使用 `weight` 本身，不加 1，初始权重为全一。gate 是另一条投影分支产生的张量，与 x 一一对应，不是布尔开关。

为了对齐 Transformers 5.3.0 的 PyTorch 参考路径，实际精度转换顺序为：

```python
normalized = 在 FP32 中计算归一化
scaled = weight * normalized.to(x.dtype)
gated = scaled * silu(gate.float())
output = gated.to(x.dtype)
```

其中第一次转回输入精度是参考行为的一部分。全部合并成 FP32 公式，数学形式虽相同，但低精度结果不一定逐元素相同。检查点的线性注意力 norm 权重是 F32；后续加载和设备移动时仍需关注参数精度，不能以“用 FP32 做归一化”代替“保存 FP32 参数”。

## 3. 对齐验证

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_norm.py' -v
```

本次 4 项测试通过：

- 验证普通 Norm 的零偏移权重、非零缩放和输入不被改写。
- 验证零输入、零 gate 的行为。
- 对照官方两种 RMSNorm：CPU/CUDA、FP32/BF16 输入、FP32/BF16 权重、128/256/1024 维、连续/非连续布局，共 96 次算子结果对比，使用 `atol=0, rtol=0`，均逐元素一致。
- 从本地官方检查点读取全部 79 个文本归一化权重，用 BF16 输入逐一对照官方实现，均逐元素一致。

随机输入测试固定随机种子。真实检查点未下载时，真实权重测试会明确跳过。原环境没有 Qwen3.5 官方类时，只运行两项基础语义测试，官方对齐测试会明确跳过；实际官方对齐应使用上面的参考环境命令。

该结果说明这两个独立算子在本次覆盖的输入下与固定版本参考一致，不代表完整模型、性能或融合内核已验证。

## 下一步

实现文本路径的位置编码：支持 Qwen3.5 的 partial rotary，并与官方旋转输出对齐。图像/视频的完整位置构造留到多模态阶段。

参考：

- https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py
