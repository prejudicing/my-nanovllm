# 第二课：Qwen3.5-0.8B 权重结构

## 本次实际检查结果

仓库：`Qwen/Qwen3.5-0.8B`

修订：`2fc06364715b967f1860aea9cf38778875588b17`

检查工具：`scripts/inspect_qwen35_weights.py`。只读取 Safetensors 前 8 字节及 JSON 头部，下载权重头共 59,848 字节，没有下载完整张量数据。仓库接口的 JSON 请求不计入该字节数。

本次文件：`model.safetensors-00001-of-00001.safetensors`。

元数据清单保存在 `models/Qwen3.5-0.8B/weight_manifest.json`，包含名称、形状、dtype、元素数、字节数、来源文件。清单不是可以加载的权重文件。

488 个实际存储张量分成：

| 名称前缀 | 张量数 | 当前实现范围 |
| --- | ---: | --- |
| `model.language_model.` | 320 | 第一阶段需要的文本骨干 |
| `model.visual.` | 153 | 后续视觉适配 |
| `mtp.` | 15 | 当前暂不实现 |

## 为什么先看权重名

原引擎通过完整名称 `model.get_parameter(name)` 找参数。原 Qwen3 是 `model.layers.0...`，本检查点则是 `model.language_model.layers.0...`。因此新模型的模块层级和加载映射必须明确对应，不能直接沿用原加载器并假定名字相同。

## Full Attention：以层 3 为例

以下省略公共前缀 `model.language_model.layers.3.self_attn.`：

| 参数 | 形状 | 需要注意的地方 |
| --- | --- | --- |
| `q_proj.weight` | `[4096, 1024]` | 输出宽度为 2 × 8 个 Q 头 × 256，包含 Q 和输出门控分支；具体拆分按参考 forward 实现 |
| `k_proj.weight` | `[512, 1024]` | 2 个 KV 头 × 256 |
| `v_proj.weight` | `[512, 1024]` | 同上 |
| `o_proj.weight` | `[1024, 2048]` | 8 个 Q 头的注意力输出回到隐藏维度 |
| `q_norm.weight` / `k_norm.weight` | 各 `[256]` | 按头维度归一化 |

因此旧 Qwen3 的 QKV 合并宽度和拆分逻辑不能直接照搬；门控分支的排列要通过参考实现确认，形状本身不足以说明所有计算步骤。

## Gated DeltaNet：以层 0 为例

以下省略公共前缀 `model.language_model.layers.0.linear_attn.`：

| 参数 | 形状 | 用途提示 |
| --- | --- | --- |
| `in_proj_qkv.weight` | `[6144, 1024]` | 线性注意力的 Q/K/V 投影，三部分宽度各为 2048 |
| `in_proj_z.weight` | `[2048, 1024]` | 输出门控相关投影 |
| `in_proj_a.weight` / `in_proj_b.weight` | 各 `[16, 1024]` | 状态更新相关参数投影；具体激活与计算公式待参考实现对齐 |
| `conv1d.weight` | `[6144, 1, 4]` | 深度卷积，核宽为 4，需要跨轮维护卷积状态 |
| `A_log` | `[16]`，F32 | 状态更新参数 |
| `dt_bias` | `[16]`，BF16 | 状态更新偏置 |
| `norm.weight` | `[128]`，F32 | 输出归一化相关参数 |
| `out_proj.weight` | `[1024, 2048]` | 返回隐藏维度 |

不能把所有参数一律按 BF16 源权重处理：该检查点确实包含 F32 参数。后续模型需要有意识地确定参数与状态计算精度，而不是无意地通过 copy_ 全部转换。

## 共享词表权重

`model.language_model.embed_tokens.weight` 为 `[248320, 1024]`。本文件没有独立的 `lm_head.weight`，与 `tie_word_embeddings=true` 一致，文本输出投影需要共享嵌入权重。

## 如何使用

已有清单直接用文本编辑器打开。重新生成到新路径：

```bash
.venv/bin/python scripts/inspect_qwen35_weights.py \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --output models/Qwen3.5-0.8B/weight_manifest-repeat.json
```

如果服务器不支持 HTTP Range 或返回错误范围，工具拒绝继续，避免意外下载整个权重文件。工具按仓库中的 Safetensors 文件逐个读取，若包含同名参数的多套检查点则报错，不擅自选择一套。

测试：

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_inspect_qwen35_weights.py' -v
```

额外实测检查了官方配置的全部 24 个文本层：Full Attention Q/K 投影和线性注意力 QKV/卷积形状均与配置一致。此处只验证结构，不代表已验证模型数值正确性。

下一步是在独立参考环境中加载文本模型，建立固定输入的隐藏状态和 logits 基线，再开始实现算子。

参考：

- https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17
- https://github.com/safetensors/safetensors#format
