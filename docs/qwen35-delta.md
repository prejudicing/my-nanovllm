# 第八课：Gated DeltaNet 循环状态更新

实现：`nanovllm/layers/qwen35_delta.py`，函数 `gated_delta_rule`。

本步实现可读的逐token递推，不实现FLA优化内核。线性投影、卷积、递推、输出门控Norm的完整组合留到下一步；引擎尚未接入。

## 1. 与普通 Attention 的不同

Full Attention保存逐token的历史K/V，当前Q查询这些历史。

这个递推则用一个固定形状的矩阵S汇总过去的信息，每个token更新S，再用Q读取S。不需要在这个算子里建立完整的QK注意力矩阵，也没有softmax。

```text
输入当前Q、K、V和门控参数
  → 衰减旧状态
  → 用K读取旧状态，得到V的预测
  → 根据预测误差修正状态
  → 用Q读取更新后的状态
```

这只是整个模型中linear_attention层的机制，不能据此移除full_attention层的KV。

## 2. 单个头的公式

将k、q视为长度Dk的列向量，v为长度Dv的向量，S的形状为 `[Dk,Dv]`：

```text
S_decay = exp(g) × S_old
prediction = kᵀ × S_decay
correction = beta × (v − prediction)
S_new = S_decay + k ⊗ correction
output = (q / sqrt(Dk))ᵀ × S_new
```

`⊗` 是外积，结果为 `[Dk,Dv]`。这里k和q默认已做L2归一化：除以 `sqrt(sum(x²) + eps)`，不是前面RMSNorm使用的均方根归一化。

- `g`：对数衰减，模型通常生成非正值，`exp(g)` 才是实际衰减系数。
- `beta`：已过sigmoid的更新强度，每个token、每个头一个数。
- `prediction`：当前K从旧记忆中读取的V预测。
- `correction`：预测与实际V之间的差异，决定状态修正量。

上层会计算：

```python
beta = sigmoid(in_proj_b(hidden))
g = -exp(A_log.float()) * softplus(in_proj_a(hidden).float() + dt_bias)
```

本函数接收计算好的g和beta，不再次做sigmoid或将g误当作直接衰减系数。

## 3. 手算一个例子

先关闭Q/K归一化，只使用一个头且Dk=Dv=1：

```text
q=k=1，g=0（不衰减），beta=0.5，初始S=0

第1个token的v=2：
  prediction=0
  correction=(2−0)×0.5=1
  S=0+1×1=1
  output=1

第2个token的v=4：
  prediction=1
  correction=(4−1)×0.5=1.5
  S=1+1×1.5=2.5
  output=2.5
```

历史信息通过S传到下一步，不是将每个历史token继续拼接在状态中。

## 4. 接口和形状

```python
output, state = gated_delta_rule(q, k, v, g, beta)
next_output, next_state = gated_delta_rule(next_q, next_k, next_v, next_g, next_beta,
                                          initial_state=state)
```

| 数据 | 形状与精度 |
| --- | --- |
| Q、K | `[B,T,H,Dk]` |
| V | `[B,T,H,Dv]` |
| g、beta | `[B,T,H]` |
| state | `[B,H,Dk,Dv]`，FP32 |
| output | `[B,T,H,Dv]`，恢复到Q的输入精度 |

本函数要求头数已对齐。如果配置的V头多于K头，上层需要先按照模型规则扩展Q/K。

`initial_state=None` 表示从全零状态开始；传入状态则接着计算整段新输入，既支持一个token，也支持多个token。旧状态不会被原地修改。

`output_final_state=False` 表示不返回最终状态，但计算输出时仍会执行状态更新。

## 5. 状态精度和大小

递推在FP32中执行，状态也保持FP32，不随着BF16输入而变成BF16。L2归一化先按官方参考的输入精度顺序执行，然后转FP32进入递推。

本地0.8B模型每层每条请求：

```text
16个头 × 128 × 128 × 4字节 = 1 MiB
```

18个线性注意力层的循环状态合计约18 MiB/请求，此外还有卷积状态和6个Full Attention层的KV。循环状态不随序列长度增加，但并发请求增加时仍然会消耗显存，后续必须管理状态slot的分配和释放。

## 6. 验证结果与精度边界

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_delta.py' -v
```

新增8项测试覆盖：

- 手算更新公式；beta为零时只衰减、不写入新信息。
- 整段、逐token、多段执行，以及旧状态不被改写。
- 固定已归一化的输入后，单独验证状态续接逐元素一致。
- 形状和FP32状态约束。
- CPU/CUDA、FP32/BF16、有无初始状态、有无Q/K归一化，与官方recurrent函数逐元素一致。
- 长度1、63、64、65，与官方chunk算法比较，覆盖64-token块边界及非零初始状态。
- 真实18个线性注意力层：重算输入Norm、QKV投影、卷积、g和beta，最终循环状态与保存的官方FP32 Prefill快照对齐，容限 `atol=1e-5, rtol=1e-4`。

chunk与recurrent算法的浮点计算顺序不同，因此比较输出使用FP32约2e-5、BF16约2e-2容限，FP32状态比较使用2e-5容限，不宣称两种算法位级相同。

特别注意CPU BF16：官方L2归一化在不同输入分段大小下也可能出现舍入差异。本机诊断中归一化差异达到约0.0039～0.0078；同一分段路径下本实现与官方仍逐元素一致。对应的跨分段测试使用1e-2绝对/相对容限；若先固定归一化结果再分段，递推输出与状态均逐元素一致。这样将归一化误差与状态续接错误分开验证，没有把低精度误差说成完全一致。

这一步验证的是独立的递推算子及真实Prefill状态，不代表已解决完整混合模型所有调度、抢占或缓存复用问题。

## 下一步

组合完整Gated DeltaNet层：投影 → 因果卷积 → Q/K/V拆分 → 循环状态更新 → 门控RMSNorm → 输出投影，并验证两个状态在同一次续段中正确衔接。

参考：

- https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py
