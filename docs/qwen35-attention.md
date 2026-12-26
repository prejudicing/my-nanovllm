# 第六课：单卡 Full Attention

实现：`nanovllm/layers/qwen35_attention.py`，类名 `Qwen35FullAttention`。

本步把已对齐的 RMSNorm、文本 RoPE 与线性投影组合起来，验证单个 Full Attention 层。没有接入 ModelRunner、BlockManager、张量并行或 CUDA Graph，也没有改动原 Qwen3 模型。

## 执行顺序

```text
hidden_states
  → Q/gate、K、V 线性投影
  → 分离每个头的 Q 和 gate
  → Q/K RMSNorm
  → Q/K partial RoPE
  → 与历史 K/V 拼接
  → GQA 因果注意力
  → 注意力输出 × sigmoid(gate)
  → o_proj
```

这是可读 PyTorch 版本，会显式生成注意力分数矩阵并在计算时展开 GQA。不应拿它代表 FlashAttention 的性能。等状态与完整模型正确后，再替换高效内核并连接分页缓存。

## 1. Q 和门控如何排列

本地 0.8B 的 `q_proj.weight` 是 `[4096,1024]`，其中 Q 和 gate 各占2048个输出特征。但它们在参数和投影输出中是按头交错排列：

```text
[Q头0的256维, gate头0的256维,
 Q头1的256维, gate头1的256维,
 ...]
```

因此先 reshape 再在每个头内拆分：

```python
q_gate = q_proj(x).view(B, T, num_heads, 2 * head_dim)
q, gate = q_gate.chunk(2, dim=-1)
```

不能先将整个4096维输出切成前2048维Q、后2048维gate。之后Q进行Norm和RoPE，gate则在注意力输出之后使用。

这里的输出门控是 `sigmoid(gate)`，与 Gated DeltaNet Norm 中的 `SiLU(gate)` 不是同一个运算。

## 2. GQA：Q头多，缓存头少

本模型有8个Q头、2个KV头，每4个Q头共享一组K/V。参考实现使用 `repeat_interleave` 在计算中展开K/V，但返回的缓存仍只有2个头。

```text
缓存：[B, 2, 历史长度, 256]
计算时：[B, 8, 历史长度, 256]
```

Q/K先做RMSNorm，再对每头前64维做RoPE。进入缓存的K已经旋转过，历史K不能在下一轮再旋转一次；V不旋转。

## 3. 续接缓存时的因果遮罩

如果已有3个历史token，本轮输入2个新token：

```text
             历史0 历史1 历史2 新3 新4
新3的Q：       可    可    可   可  禁止
新4的Q：       可    可    可   可   可
```

这不是左上对齐的普通2×5下三角遮罩。查询的时间下标需要加上历史长度，才能允许它看到全部过去和自身，禁止未来。

注意，因果顺序由序列中的先后关系决定；RoPE使用调用者传入的绝对位置，两者不要混成物理缓存地址。

## 4. 简单缓存接口

```python
layer = Qwen35FullAttention(text_config, device="cuda", dtype=torch.bfloat16)
output, cache = layer(x, positions)
next_output, next_cache = layer(next_x, next_positions, past_key_value=cache)
```

- `x`：`[B,T,hidden_size]`。
- `positions`：`[B,T]`。
- `cache`：`(key,value)`，各为 `[B,KV头数,S,head_dim]`。
- `output`：`[B,T,hidden_size]`。
- `use_cache=False`：仍可读取传入历史，但不返回新缓存。

缓存由调用者持有，层本身没有某条请求的可变KV状态，所以不传历史即从空状态计算，不会自动串用上一条请求的数据。追加时生成新张量，不改写旧缓存。

当前仅支持单卡、等长且无padding的batch；不支持一批请求不同历史长度，也没有状态slot或分页块。本步的cat缓存是为了先验证数学计算，不是替代后续的分页缓存方案。

参数精度在构造时指定。RoPE频率保持FP32，不对整个模块调用 `.bfloat16()` 来降低buffer精度。

## 5. 实测验证

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_attention.py' -v
```

新增4项测试：

- 因果性：修改未来输入，不影响前面token的输出。
- 请求缓存隔离、旧缓存不被改写、无缓存返回与无效输入检查。
- 小规模随机权重：CPU/CUDA、FP32/BF16、带/不带bias。比较整段6-token Prefill、6次单token执行、3+2+1分块执行，每次输出及K/V均与官方eager参考使用零容差对齐。
- 真实检查点：6个Full Attention层各加载自己的实际参数，以已保存的真实层边界隐藏状态为输入，FP32/BF16输出和KV均与官方对齐。该测试隔离Attention，不包含Decoder输入Norm，也不等价于完整模型对齐。

这里Full Attention的分块续接已验证。此前发现的官方完整模型续段问题来自线性注意力状态路径，并不意味着Full Attention也不能续接。

## 下一步

实现 Gated DeltaNet 的因果深度卷积及卷积状态更新，先验证整段、单token与多token续段的一致性，再实现循环状态更新公式。

参考：

- https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py
