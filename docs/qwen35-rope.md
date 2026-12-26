# 第五课：纯文本 RoPE 与部分维度旋转

实现：`nanovllm/layers/qwen35_rope.py`。

本步只实现 `rope_type=default` 的纯文本路径，尚未接入完整模型；不实现图像/视频的三轴位置构造，也不支持动态位置缩放变体。原 Qwen3 RoPE 保持不变。

## 1. 为什么不能直接复用原来的 RoPE

原层要求 `rotary_dim == head_size`，即旋转头内所有维度。本地 Qwen3.5-0.8B 配置为：

```text
head_dim = 256
partial_rotary_factor = 0.25
rope_theta = 10000000
rotary_dim = int(256 × 0.25) = 64
```

因此每个头分成两部分：

```text
[前64维：旋转][后192维：原样保留]
```

前64维又分成两个32维向量，配对旋转 `(0,32)、(1,33)…(31,63)`，不是相邻维度 `(0,1)、(2,3)` 配对。K 使用同样操作，V 不参与 RoPE。

## 2. 位置如何变成旋转角度

对参与旋转的一半频率，计算：

```text
inv_freq[j] = 1 / theta ** (2j / rotary_dim)
freqs[p,j] = position[p] × inv_freq[j]
angles = concat(freqs, freqs)
```

再求 cos/sin，按每个 token 的位置广播到所有头。频率和角度用 FP32；cos/sin 转成输入 Q/K 的精度，再按官方运算顺序旋转。输入不被原地修改。

## 3. 为什么纯文本不需要实现三轴 MRoPE

官方模型的 RoPE 会处理时间/高度/宽度三个轴。纯文本路径的这三个位置相同，因此不论 interleaved MRoPE 从哪个轴取频率，取出的值都相同。本步只计算这一份等价频率。

这不意味着多模态已经支持。图像/视频三个轴可能不同，必须另行实现位置构造和交错选择。本接口遇到三维 positions 会明确报错，不悄悄当成文本处理。

## 4. 接口与数据形状

```python
rope = Qwen35TextRotaryEmbedding.from_config(text_config, device="cuda")
q, k = rope(positions, q, k)
```

支持两种布局：

| positions | Q | K |
| --- | --- | --- |
| `[T]` | `[T, Q头数, head_dim]` | `[T, KV头数, head_dim]` |
| `[B,T]` | `[B,T,Q头数,head_dim]` | `[B,T,KV头数,head_dim]` |

展平模式与 nano-vllm 的输入形状一致。各请求可以在 positions 中重新从零编号；已有前缀或 decode 时，应使用真实绝对位置，不能因为换一轮或换一个块就从零开始。

注意 FP32 频率 buffer：模块可以 `.to(device)`，输入可以是 BF16，但不要调用 `.bfloat16()` 改变频率精度。该情况目前会明确报错，以免后续误用。未来若对整个模型转换 dtype，需要特意保留或重建这些 FP32 buffer。

本实现只为本轮位置生成 cos/sin，不提前创建覆盖最大位置范围的查找表。无可学习参数，频率 buffer 不写入 state_dict。

## 5. 对齐与边界验证

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_rope.py' -v
```

新增 5 项测试：

- 位置0时结果不变，非旋转维度逐元素保持一致，输入不被改写。
- 展平的不同请求可以使用相同的位置编号。
- 使用原始绝对位置时，将输入拆成两段旋转与整段旋转一致。这里只验证 RoPE，不代表整个混合模型已支持分块续接。
- 无效尺寸、动态缩放、三轴位置、频率 buffer 被降精度等情况明确报错。
- 对照 Transformers 5.3.0：CPU/CUDA、FP32/BF16、旋转比例0.25/0.5/1、展平/批量、连续/非连续，共48组输入。比较 cos、sin、旋转后的Q和K，共192次张量对比，全部使用 `atol=0, rtol=0`。位置覆盖0、短位置、4096以及262143，Q为8头、K为2头。

逐元素一致的前提是用相同设备初始化频率。CPU计算后搬到CUDA，与直接CUDA计算频率可能存在极小浮点差异；长位置会放大角度差异。测试让两边使用相同初始化设备，而不是放宽容限掩盖差异。

## 下一步

使用已验证的 RMSNorm 和 RoPE 实现单卡 Full Attention：明确 Q/门控在每个头内的排列，完成 GQA、因果注意力和输出门控的数值对齐。先用可读 PyTorch 版本验证，再接分页缓存与调度。

参考：

- https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py
