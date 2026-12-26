# 第十一课：将请求与逐层状态连接起来

实现：`nanovllm/engine/qwen35_executor.py`。

本步新增两部分：

- `Qwen35RequestStateManager`：按seq_id管理状态对象及slot占用。
- `Qwen35RequestExecutor`：读取Sequence的本轮计划，执行对应输入段，返回logits或采样token。

尚未连接原Scheduler/ModelRunner，不修改原Qwen3流程。

## 1. 从seq_id找到全部层状态

```text
Sequence A.seq_id → slot 0 → Qwen35ModelState
                              ├─ 每层的Delta双状态或(K,V)
                              └─ num_tokens：模型已经计算到哪里

Sequence B.seq_id → slot 1 → 另一份完整模型状态
```

本轮列表从[A,B]变成[B,A]时，状态跟着seq_id，不跟着批次下标，也不能让两个相同文本的请求无条件共享循环状态。

这里的slot只是固定容量的**对象管理槽**，内部保存GPU张量的引用，不是预分配的连续GPU状态池。容量限制的是活跃请求数，不保证每条请求随长度增长后的显存一定足够；Full Attention仍用参考模型的追加式KV，尚未改为分页池。

## 2. 执行器如何读取Sequence

```python
start = seq.num_cached_tokens
count = seq.num_scheduled_tokens
tokens = seq[start:start + count]
```

在计算前，必须验证：

```text
seq.num_cached_tokens == 对应模型状态的num_tokens
```

新请求没有模型状态时，进度只能为0。Decode则要求已有状态，本轮只安排1个token，而且缓存进度恰好比token总数少1。

若Sequence声称已经有100个token的KV，但执行器没有相应的卷积/循环状态，直接拒绝。不能把原BlockManager中的“KV前缀命中”当作完整混合模型状态命中。

## 3. 谁更新请求进度

执行器只提交自己的模型状态，不改写Sequence：

```python
executor = Qwen35RequestExecutor(model, max_requests=8, greedy=True)
seq.num_scheduled_tokens = 2
logits = executor.execute([seq], is_prefill=True)

# 以下相当于外部postprocess的工作，本步尚未自动接入Scheduler。
seq.num_cached_tokens += seq.num_scheduled_tokens
seq.num_scheduled_tokens = 0
```

最后一段Prefill或Decode也可直接调用：

```python
token_ids = executor.run(seqs, is_prefill)
```

返回顺序与seqs一致。默认按各请求temperature做softmax和multinomial采样；`greedy=True`用于可复现验证。采样分布与原采样器同为温度调节后的分类分布，但算法和随机数消耗方式不同，不保证同一个种子生成相同token。

未完成分块Prefill的采样结果仍应由后处理忽略，不能提前追加。成功执行后必须先推进Sequence进度，再对该请求执行下一轮，否则进度一致性检查会报错。

## 4. 释放、抢占与重算

请求完成或取消后：

```python
executor.release(seq.seq_id)
```

管理器清除引用，slot归还空闲队列。重复release安全，未知ID返回False。slot重新分配后不保留上一条请求的状态。

模拟抢占时，外部还需要保留token历史、重置Sequence缓存进度并放回等待队列：

```python
executor.release(seq.seq_id)
seq.num_cached_tokens = 0
# 下一轮从已有token历史的开头重新Prefill。
```

不能只将计数清零、却保留旧循环状态；本执行器会检测不一致。原Scheduler的抢占钩子尚未自动调用这里的release，下一阶段需要明确接线。

`close()`清空所有请求状态，不卸载模型权重。清除引用也不保证nvidia-smi中的占用立即下降：外部可能仍持有旧状态，PyTorch分配器也可能保留空闲显存缓存。

## 5. 一轮中途失败怎么办

执行器先检查本轮全部请求和slot容量，防止执行到第二条才发现计划无效。

随后暂存本轮的新状态，所有请求前向成功后才提交。`run()`还会等采样成功后再提交：

```text
检查整轮计划 → 预留新请求slot → 逐请求计算 → 采样 → 提交新状态
                                            ↘ 失败：保留旧状态，释放新slot
```

底层模型不会原地改写旧状态，所以已算到一半但未提交的状态可以丢弃。这里回滚的是本执行器的状态引用，不包括CUDA严重错误恢复、随机数状态、外部调度器已经执行的修改，也不是投机解码的快照回滚机制。

## 6. 实测验证

```bash
.venv-qwen35-ref/bin/python -m unittest discover \
  -s tests -p 'test_qwen35_executor.py' -v
```

本步新增8项测试：

- slot容量、释放和复用。
- A分块Prefill、B插入、A继续，再按[B,A]顺序Decode；与各请求独立完整重算结果对照。
- 抢占后保留token历史重算，完成后新请求不串用状态。
- 不安全前缀、重复请求、错误Decode与容量不足在模型计算前拒绝。
- 第二条请求前向失败时，第一条旧状态未提交，新请求slot被归还，旧请求可重试。
- 采样失败时不推进模型状态。
- 成功采样使用指定温度，并将Sequence的进度与token更新留给后处理。
- 真实0.8B FP32模型的两条请求交错Prefill、交换顺序Decode，与各自独立重算对照，关闭TF32，使用 `atol=3e-5, rtol=1e-4`。

## 下一步与限制

**接收多个seq不代表本步实现了高效GPU batching。** 当前逐请求调用模型，只把末尾logits堆成批次采样。这是为了先建立正确的请求生命周期，不是性能优化结果。

下一步接入调度器生命周期和取消/完成/抢占通知，并为Qwen3.5设计独立缓存预算及状态slot池。随后再实现变长请求批量计算、分页Full Attention KV、混合架构安全的前缀复用。不能直接套用原来只计算全层KV的容量公式。
