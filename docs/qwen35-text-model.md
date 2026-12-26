# 第十课：组合完整纯文本模型并生成

实现：`nanovllm/models/qwen35.py`。运行入口：`scripts/run_qwen35_text.py`。

现在已有独立的单卡Qwen3.5纯文本参考模型，实际加载0.8B权重并完成生成。它尚未接入原有LLMEngine、Scheduler、BlockManager，不代表优化推理引擎已经完成。

## 1. 从模块到完整模型

```text
input_ids [B,T]
  → Embedding
  → 按layer_types执行24个Decoder
      ├─ 输入Norm
      ├─ Gated DeltaNet 或 Full Attention
      ├─ 第一次残差相加
      ├─ 后注意力Norm
      ├─ MLP：down(SiLU(gate(x)) × up(x))
      └─ 第二次残差相加
  → 最终Norm
  → LM Head
  → logits [B,T,vocab_size]
```

`Qwen35DecoderLayer`选择具体注意力类型，`Qwen35MLP`实现门控前馈。残差相加保持可读形式，暂不做融合。

本地模型的输入Embedding与LM Head共享同一个Parameter；创建LM Head时不额外分配完整输出矩阵后再丢弃。`hidden_states`可选记录每层输入及最后Norm输出，共25个，与固定参考版本的边界语义对应。

## 2. 请求状态：每层一份，加统一进度

```python
@dataclass(slots=True)
class Qwen35ModelState:
    layers: tuple
    num_tokens: int
```

- 线性注意力层：`Qwen35DeltaState(conv, recurrent)`。
- Full Attention层：`(K,V)`。
- `num_tokens`：已经计算的历史长度，下一段默认位置从这里开始。

调用：

```python
first = model(input_ids, output_hidden_states=True)
next_result = model(next_input_ids, state=first.state)
```

返回对象包括 `logits`、`state` 和可选的 `hidden_states`。整段和多token续段都可以调用同一forward。状态缺失、层数错误、Full Attention缓存长度与总进度不一致时会报错。

这仍是等长、无padding的batch接口，各行共享历史长度。不同请求长度的连续批处理、逐请求state slot管理尚未实现。当前各层返回新状态，调用者需要主动保留并传递它，不会通过模块全局字段自动记住上一条请求。

## 3. 严格权重加载

`load_weights(path)`只处理未量化浮点权重：

```text
model.language_model.* → model.*
model.visual.*         → 明确忽略
mtp.*                  → 明确忽略
```

检查名称、形状、重复项和完整性，缺失或未知文本权重直接报错。共享LM Head若也保存了单独条目，需要与Embedding一致，不能默默用后加载的覆盖先加载的。

实际0.8B检查点加载320个文本Parameter，忽略153个视觉张量和15个MTP张量。没有实现FP8反量化。加载失败时可能已有部分Parameter写入，不能继续把该实例当作已验证的模型使用。

关键精度仍由构造器控制：A_log、线性注意力门控Norm和循环状态保留FP32，其余参数使用所选dtype。不要加载后对整个模型调用 `.bfloat16()`。

## 4. 运行自实现生成

```bash
# 使用已有参考环境与已下载的检查点
.venv-qwen35-ref/bin/python scripts/run_qwen35_text.py \
  --dtype float32 --prompt 'The capital of France is' --max-new-tokens 16

# BF16采用前述混合精度策略
.venv-qwen35-ref/bin/python scripts/run_qwen35_text.py \
  --dtype bfloat16 --prompt 'The capital of France is' --max-new-tokens 16
```

这是普通文本输入，不是聊天模板。示例使用greedy选择末尾最高分token，遇到EOS或生成上限结束。默认限制输入不超过128个token，因为参考Attention显式构造注意力矩阵；这里不用于长上下文性能评估。

本机FP32实际生成的16个token与已保存官方基线一致，文本为：

```text
 Paris.
The capital of France is Paris.
The capital of France is
```

该结果用于验证执行链路，不代表聊天质量评测。`--output 新目录`可保存生成记录，已有目录不会覆盖。本次运行产物在 `artifacts/qwen35-text-fp32/` 和 `artifacts/qwen35-text-bf16/`。

## 5. 端到端对齐结果

同一0.8B检查点、RTX 3060、5-token固定输入、关闭TF32：

| 项目 | 最大绝对误差 |
| --- | ---: |
| FP32 Prefill logits vs官方已存基线 | 约1.05e-5 |
| FP32 Decode logits vs官方已存基线 | 约6.91e-6 |
| FP32的25个隐藏边界中的最大误差 | 约1.62e-5 |
| 自实现FP32分两段 vs自己的整段Prefill | 约1.24e-5 |

FP32回归使用 `atol=3e-5, rtol=1e-4`。新增测试还覆盖小模型CPU/CUDA、FP32/BF16的完整Prefill/Decode，以及严格加载、共享权重、请求状态和因果性。

为公平比较BF16，参考脚本新增 `--preserve-linear-fp32`，从原检查点恢复A_log和门控Norm的F32数值，而不是将已经舍入的BF16参数再转为F32。本次新基线存放在 `artifacts/qwen35-reference-bf16-mixed/`，不会替换旧基线：

```bash
.venv-qwen35-ref/bin/python scripts/qwen35_reference.py \
  --preserve-linear-fp32 --output artifacts/新的混合精度参考目录
```

该输入下，自实现与同策略官方参考的BF16 Prefill logits最大/平均绝对误差约为0.125/0.0104，Decode最大误差约0.171875，最高分token相同。自实现BF16分段与整段末尾logits最大差异约0.15625。

这是低精度路径的实测差异，不是逐元素一致。测试为这个短输入设置最大0.25、Prefill平均0.03的回归预算，并检查最高分token；不能把这些预算推广到其他模型、上下文或任务，也不能以此替代质量评估。更严格的数学正确性主要由FP32端到端对齐和前面的独立算子测试支撑。

## 6. 验证命令与当前限制

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_model.py' -v
```

本步新增6项模型测试，真实模型测试要求本地权重、对应基线和CUDA，缺少时明确跳过。

当前没有变长批处理、分页KV/状态池、抢占与前缀复用集成、多GPU、CUDA Graph、多模态、投机解码或高效线性注意力内核。不要用原 `LLM(...)` 加载此模型；仍应使用本步的独立入口。

下一步先接入请求状态管理：为每条请求持有逐层状态，明确创建、续接、结束和释放，再对接原调度器；不能只替换ModelRunner中的模型类名。
