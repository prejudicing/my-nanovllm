# 第十五步：直接读取分页KV的FlashAttention后端

本步新增`nanovllm/layers/qwen35_flash_attention.py`，提供可选`flash`后端。
原有`reference`后端继续作为数值对照。选择随模型调用参数传递，不改写模型的全局后端，
因此两个引擎可以共享同一个模型，分别使用不同Attention实现进行对照。

## 与上一节的区别

上一节每层先把分页历史读成连续张量，再与当前段拼接，最后构造得分矩阵。
现在FlashAttention内核直接接收物理KV池、块表和有效长度；历史不再通过`read()`重建。
Q/K归一化、RoPE、GQA头关系、输出门控及输出投影保持原有语义。

```
当前段Q ───┬─ 历史分支：FlashAttention直接读取旧分页KV ─── O_history、LSE_history
           │
           └─ 当前分支：FlashAttention读取当前段的新KV ─── O_current、LSE_current
                                                        │
                                      根据两组LSE加权合并
                                                        │
                                              gate → o_proj
```

当前分支也调用`flash_attn_with_kvcache`，把当前段K/V当作只读连续cache。
历史分支传入`block_table`，让同一个接口直接读取分页cache。
两个调用都不传用于原地更新缓存的`k=`、`v=`参数，前向过程不修改物理池。
没有历史时只运行当前分支。

接口已按本地`flash-attn==2.8.3.post2`的签名及源码检查。
有关分页cache形状和`return_softmax_lse`的定义，可查阅[官方接口源码](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)。
本步不使用会返回诊断注意力矩阵的`return_attn_probs=True`。

## 两段结果为什么能合并

对某个query，历史和当前可见token是两个不相交的集合。设它们的softmax分母为：

```
Z_history = sum(exp(历史得分))
Z_current = sum(exp(当前可见得分))
```

两次Attention分别返回归一化输出O，以及`LSE = log(Z)`。
完整结果是：

```
O = Z_history / (Z_history + Z_current) * O_history
  + Z_current / (Z_history + Z_current) * O_current
```

这不是取两个输出的平均值。代码用FP32的`logaddexp`和指数差计算权重，
避免直接计算大指数导致溢出，最后转回输入精度。
合并的是同一套注意力在两个key集合上的结果，不引入近似筛选或KV压缩。
两段输出各自已经过半精度舍入，所以与一次性计算仍有浮点误差。

## 因果遮罩如何设置

假设已经缓存100个token，本轮处理位置100、101、102：

- 历史分支：这三个query都能看全部旧token，`causal=False`。
- 当前分支：位置100只能看本轮第一个token；101能看前两个；102能看全部三个，`causal=True`。

两组可见集合合起来，就是每个query应当看到的完整因果上下文。
如果给历史分支直接套上不匹配的三角遮罩，会错误地隐藏合法历史。
Decode时当前段只有一个token，上述逻辑仍成立。

## 新KV何时写入缓存

Flash分支返回`Qwen35KVDelta`，保存：

```
past:  旧分页KV句柄，首轮为None
key:   [1, KV头数, 本轮token数, head_dim]
value: [1, KV头数, 本轮token数, head_dim]
start: 已提交历史长度
```

它不保存完整历史。执行器完成本轮前向与采样后，混合状态池先把线性状态复制到非活跃bank，
再将这些KV后缀写入物理块池，最终统一发布缓存长度、块表和线性bank。
提交后模型状态里的Full Attention项仍是`Qwen35PagedKV`句柄。

这保留了上一节的重试机制：前向或采样失败时还没有写入KV；提交复制失败时，
旧有效前缀、元数据及线性bank仍然可用。物理池继续负责跨块后缀写入和新块回收。
`Qwen35KVDelta`是未提交结果，不能直接当作下一轮历史状态使用。

## 使用方法

当前Flash路径支持单请求CUDA FP16/BF16，head_dim为8的倍数且不超过256，
物理块大小为256的倍数。引擎仍逐请求执行，尚未将多个请求融合为一次Attention调用。
CPU或FP32使用`reference`，不支持的显式Flash配置会直接报错，不静默回退。

```python
engine = Qwen35Engine.from_pretrained(
    'models/Qwen3.5-0.8B-reference',
    max_requests=2,
    max_model_len=256,
    use_paged_kv=True,
    attention_backend='flash',
    greedy=True,
)
```

该入口默认BF16。命令行可运行：

```
.venv-qwen35-ref/bin/python scripts/run_qwen35_engine.py \
  --dtype bfloat16 --attention-backend flash --cache-budget-mib 64 --trace \
  --output artifacts/qwen35-engine-flash-bf16

.venv-qwen35-ref/bin/python -m unittest discover -s tests -v
```

省略`--attention-backend flash`即使用参考路径。缓存报告会记录实际后端。

## 本轮验证与边界

新增测试包括：LSE合并与完整softmax对照、极端分母比例、FP16/BF16 CUDA、GQA、
不连续物理块、单token/多token续段因果性、256-token跨块Decode、抢占重算、
取消复用、失败重试，以及真实0.8B逐轮logits对照。
测试会把池的`read()`替换成抛错函数，验证Flash前向与提交不依赖历史重建；
同时检查只读Attention调用没有改写物理池。

真实BF16模型固定短输入的5轮对照中，最大logits绝对差约0.161133，
各轮最大平均绝对差约0.028770，greedy token均一致。
针对该固定输入设置最大差0.25、平均差0.035的回归范围；这不是任意输入的误差保证。
独立双请求CLI生成的token也与上一节FP32报告一致，结束后所有KV块均归还。

本步消除了这条路径的历史KV重建和显式注意力得分矩阵，但有两次内核调用与LSE合并开销。
DeltaNet仍为可读递推实现，KV提交仍使用PyTorch复制；尚未做性能基准，不能据此宣称端到端加速。
CUDA Graph、跨请求融合batch、前缀共享、压缩与多模态均未在本步实现。
下一步可先建立可复现的延迟/吞吐和显存对照，再决定优化哪个瓶颈。

参考环境完整回归：84项测试全部通过。真实双请求的结果与后端配置记录位于
`artifacts/qwen35-engine-flash-bf16/report.json`。

后续进展：第十六步已建立离线延迟、吞吐与显存对照，见[qwen35-benchmark.md](qwen35-benchmark.md)。
