# 第九课：组合完整 Gated DeltaNet 层

实现：`nanovllm/layers/qwen35_linear_attention.py`。

- `Qwen35GatedDeltaNet`：单卡、无padding、等长batch的可读参考层。
- `Qwen35DeltaState`：将卷积状态与循环状态作为一个整体传递。

当前已组合完整线性注意力层，但还没有组合完整Decoder、MLP、模型和引擎；没有实现分页状态池、张量并行或高效chunk内核。

## 1. 完整计算路径

```text
hidden_states [B,T,hidden_size]
  ├─ in_proj_qkv → 因果卷积 + SiLU → 拆分Q/K/V
  ├─ in_proj_a   → 计算对数衰减g
  ├─ in_proj_b   → sigmoid得到更新强度beta
  └─ in_proj_z   → 输出门控z

Q/K/V、g、beta + 旧循环状态
  → 逐token Gated Delta递推
  → 每头做RMSNorm，再乘SiLU(z)
  → 拼回所有V头
  → out_proj → output [B,T,hidden_size]
```

卷积使用旧卷积状态，递推使用旧循环状态，两者都必须接续。只恢复一种状态，结果仍然不正确。

本层不调用RoPE、不显式构建历史KV列表，也不调用softmax。它与Full Attention是两种不同的执行路径。

## 2. 本地模型的尺寸

Qwen3.5-0.8B的线性层参数为：

```text
hidden_size = 1024
K头数 = 16，K头维度 = 128 → key_dim = 2048
V头数 = 16，V头维度 = 128 → value_dim = 2048
QKV合并投影宽度 = 2×2048 + 2048 = 6144
卷积核宽 = 4
```

QKV在这里按整段Q、整段K、整段V拆分，不是Full Attention中Q/gate逐头交错的布局。

若V头数多于K头数，V头数必须能被K头数整除，层内按分组共享规则展开Q/K，再进行递推；测试也覆盖了V头比K头多的配置。

## 3. 两种状态放在一起

```python
@dataclass(slots=True)
class Qwen35DeltaState:
    conv: torch.Tensor
    recurrent: torch.Tensor
```

对应本模型：

```text
conv：      [B,6144,4]       输入精度
recurrent： [B,16,128,128]   FP32
```

调用方式：

```python
layer = Qwen35GatedDeltaNet(text_config, device="cuda", dtype=torch.bfloat16)
output, state = layer(prefill_hidden)
next_output, next_state = layer(next_hidden, state)
```

`next_hidden`既可以只有一个token，也可以有多个token。初始不传state，就从空状态开始。层内部不持有请求状态，调用者为不同请求维护各自的state；状态的两个字段必须同时存在。当前返回新状态，不原地修改旧状态。

`use_cache=False`仍能使用传入状态计算输出，但不返回新的状态。此接口仅用于数学计算对齐，不意味着已经具备引擎中的状态slot分配与回收能力。

## 4. 精度约定

构造时的dtype控制投影、卷积和dt_bias等参数，A_log与门控Norm权重则显式保留FP32，循环状态也保留FP32。这与检查点中这两类F32权重的存储精度相对应。

不要对整个层调用 `.bfloat16()`，否则会降低这些参数的精度；当前forward遇到这种情况会明确报错。后续模型加载器需要保留这些精度，而不是无意中将所有权重统一转换。

**BF16对照使用相同的混合精度设置。** 官方独立层的Linear/Conv/dt_bias设为BF16，但A_log和门控Norm保留FP32，然后装载同一份权重。因此这些BF16结果不应声称与之前“整个官方模型按BF16加载”的旧基线完全相同；两者参数精度策略有区别。完整模型组合后需要为所选策略重新生成端到端基线。FP32状态则可以直接与此前基线对照。

## 5. 验证

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_linear_attention.py' -v
```

新增4项测试覆盖：

- CPU/CUDA、FP32/BF16：整段、逐token、2+3+2分块执行，检查因果性、两种状态的最终值、旧状态不被改写、不同调用之间不自动共享状态。
- 缺失状态、错误状态类型或意外降低关键参数精度时明确报错。
- 随机权重：K/V头数相同或V头更多，先3-token Prefill再两个单token Decode，与官方层比较输出和两种状态。
- 真实18个线性注意力层：加载各自权重，先计算Prefill再续接一个token，比较FP32/BF16输出及两种状态；FP32 Prefill状态还与此前保存的真实模型快照比较。

官方首次Prefill使用chunk算法，本实现使用逐token递推，两种浮点运算顺序不同，因此输出采用FP32约2e-5、BF16约2e-2容限。卷积状态在同一路径官方对照中逐元素一致；循环状态使用1e-5～2e-5绝对误差、2e-5～1e-4相对误差容限。跨分段比较也考虑了低精度投影、卷积及归一化的舍入差异，不宣称所有路径位级相同。

官方5.3.0完整层的多token续段存在此前记录的状态重置限制。因此没有拿它的多token续段作为正确答案；本实现通过“整段 vs 自己的分段”及官方正常Prefill/单token Decode共同验证。隔离官方单层测试时，将该层标记为最后线性层，以模拟完整模型中全局“已有状态”的条件。

## 下一步

将Full Attention、Gated DeltaNet与MLP、残差、Norm按layer_types组合成完整文本Decoder，再建立端到端隐藏状态和logits对齐。

参考：

- https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py
