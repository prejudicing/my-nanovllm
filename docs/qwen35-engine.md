# 第十二课：连接调度与请求生命周期

新增：

- `nanovllm/engine/qwen35_scheduler.py`：混合模型参考调度器。
- `nanovllm/engine/qwen35_engine.py`：请求入口、step、同步generate及生命周期API。
- `scripts/run_qwen35_engine.py`：可以直接运行并打印调度轨迹的入口。

这是新增的Qwen3.5参考路径，不是修改原Scheduler后声称其分页块已兼容混合架构。原Qwen3的LLMEngine/ModelRunner/BlockManager保持原执行逻辑。

## 1. 执行主线

```text
add_request → Sequence进入waiting
  → schedule选择本轮请求
  → Qwen35RequestExecutor：取得各请求状态、模型前向、采样、提交新状态
  → postprocess：推进Sequence缓存进度
      ├─ 未完成分块：继续留在waiting，忽略采样结果
      ├─ Prefill完成：移入running，追加首个生成token
      ├─ Decode：追加下一个token
      └─ EOS / 达到上限：移出队列、释放全部层状态
```

调度规则延续学习过的主线：Prefill优先，一轮不混合Prefill和Decode；限制请求数和Prefill token预算；只允许本轮第一个请求截取部分输入，不跳过放不下的队首请求。

一个时序区别：本路径直到postprocess成功执行完最后一段Prefill后，才移入running。schedule只设置本轮计算量，不提前移队列，因此前向/采样失败时只需撤销计划即可重试。

## 2. slot不足时不阻塞已有请求

slot限制活跃模型状态对象的数量。新请求需要slot，已完成部分Prefill的请求可继续使用自己的slot。

```text
capacity=1
A已在running，占用唯一slot
B在waiting，但没有空闲slot

schedule没有选中Prefill → 执行A的Decode
A结束释放slot → 下一轮B可以进入Prefill
```

不会因为waiting非空就一直等B，也不会为了接纳B默认破坏A的状态。

这里仍不测量GPU字节预算，slot够不代表显存一定够；没有自动在显存不足时挑选抢占对象。后续需要加入缓存预算和物理池，不能将请求数量上限当成显存容量控制。

## 3. 运行真实模型

```bash
.venv-qwen35-ref/bin/python scripts/run_qwen35_engine.py \
  --dtype float32 --prefill-budget 2 --max-new-tokens 4 --trace
```

默认两条普通文本输入：`The capital of France is`、`The capital of Japan is`。本机实际轨迹为：

```text
第1～3轮：A分段Prefill，计算量2、2、1
第4～6轮：B分段Prefill，计算量2、2、1
第7～9轮：调度[A,B]的Decode，每条每轮一个token
第9轮后：waiting/running为空，active_state_slots=0
```

各生成4个token，文本分别为 ` Paris.\nThe`、` Tokyo.\nThe`。报告保存在本次运行的 `artifacts/qwen35-engine-fp32/report.json`。脚本的 `--output 新目录` 可以保存自己的轨迹，已有目录不会覆盖。

这是纯文本greedy演示，不使用聊天模板。`--sample --temperature ...`切换到温度采样。

## 4. 同步API

```python
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm import SamplingParams

engine = Qwen35Engine.from_pretrained(
    "models/Qwen3.5-0.8B-reference",
    max_requests=2,
    max_num_seqs=2,
    max_num_batched_tokens=256,
    max_model_len=2048,
    greedy=True,
)
try:
    outputs = engine.generate(
        ["The capital of France is", "The capital of Japan is"],
        SamplingParams(max_tokens=16),
    )
finally:
    engine.close()
```

返回结果包含seq_id、text、token_ids和finish_reason，按提交顺序排列。未提供tokenizer时也可直接用token列表调用，结果的text为None。

在已有活跃请求时不允许再调用同步generate；动态接入使用下面的add_request/step，避免同步调用暗中消费其他请求。

## 5. 动态提交、取消和显式抢占

```python
a = engine.add_request(prompt_a, sp)
engine.step()
b = engine.add_request(prompt_b, sp)

engine.cancel(b)      # waiting、分块中或running均可取消，状态自动释放
engine.preempt(a)     # 已有状态时释放双状态/KV，保留token历史，回waiting重算

while not engine.is_finished():
    finished, num_tokens = engine.step()

result = engine.result(a)
```

cancel将请求标记为FINISHED，finish_reason为cancelled，不额外生成token。preempt不结束请求，也不删除已经生成的token，重算完历史后继续生成剩余部分。

完成、取消和close都会释放状态管理器的请求引用。close幂等，但不卸载模型权重；completed保存CPU结果供result查询，长驻服务还需要结果消费/清理机制。

当前是单线程参考循环，不支持step执行中并发取消、修改或重新进入step，也没有HTTP接口或流式返回。

## 6. 长度与失败处理

提交时检查token范围、采样参数，以及 `prompt长度 + max_tokens <= max_model_len`。这是保守的完整序列长度限制，避免跑到末尾才发现上下文不足，但不是显存承诺。

同步generate先检查全部输入，避免第二条无效时第一条已悄悄入队。多条采样配置数量必须匹配，不能由zip静默截断。

前向或采样失败时，执行器不提交本轮状态，scheduler.abort清零本轮计算量，队列与缓存进度可继续重试。严重CUDA错误、外部篡改Sequence或内部后处理错误不在这个恢复保证内。

## 7. 验证

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_engine.py' -v
```

新增8项测试：

- 动态到达、分块Prefill、Decode与完成释放，对照独立生成。
- 仅一个slot时，等待请求不阻塞运行请求取得进展。
- 显式抢占保留历史并重算，最终生成结果不变。
- 取消未开始、分块中和running请求。
- EOS与ignore_eos、生成长度上限。
- 前向失败后计划撤销、可重试。
- 长度校验、完整输入验证、同步API和close。
- 真实0.8B FP32：一个slot、两条请求、预算2；第一条与保存的官方生成基线一致，第二条与独立生成一致，结束后无活跃状态。

## 8. 当前达成与下一步

已经达成“请求调度 → 混合模型计算 → 状态更新 → 释放”的完整功能链路。

调度层可以形成多请求批次，但执行器仍逐请求调用GPU，不能将轨迹中的[A,B]称为已完成高效GPU batching。目前也没有预分配状态张量池、分页Full Attention KV、混合状态前缀复用、CUDA Graph、多GPU或多模态。

下一步先建立混合缓存的字节预算与状态池，再接分页KV和批量算子。只有功能正确之后测量和优化，才能证明吞吐或并发提升。
