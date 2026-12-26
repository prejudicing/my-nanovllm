# 第十八步：批量前向、单机张量并行与公共LLM入口

本步将Qwen3.5接入真正的多请求批量前向、单机多进程张量并行，以及`from nanovllm import LLM`入口。
已有图片输入、分页KV、连续调度、取消和抢占沿用同一请求生命周期。

## 现在一轮怎样执行

```
LLM根据本地config.json选择引擎
    ↓
Scheduler每轮重新选择请求，完成的退出，新请求可加入
    ↓
把各请求本轮token右补齐为[B,T_max]，准备有效长度、位置和图像embedding
    ↓
一次模型调用：embedding、各层投影、MLP、LM Head共享batch
    ↓
每个请求保留自己的conv/recurrent/KV状态与采样结果
    ↓
整轮成功后提交状态，Scheduler推进各请求
```

连续调度现在配合批量执行，不再由执行器逐个调用整个模型。
保留`batching=False`作为数值和性能对照；直接构造底层`Qwen35RequestExecutor`时默认仍是逐请求，
通过Engine或公共LLM入口则默认开启batching。

## 变长输入如何补齐

例如本轮A需要4个token，B需要2个：

```
input_ids = [[A0, A1, A2, A3],
             [B0, B1,  0,  0]]
lengths = [4, 2]
```

这些0是无效补齐槽，不能作为B的真实历史推进：

- Conv：按每行真实结束位置抽取最后K个输入，而非抽取padding后的末尾。
- DeltaNet：超过该请求有效长度后，循环矩阵保持不变。
- Full Attention：遮住无效key，KV状态只保留有效新token。
- LM Head：每个请求只取其最后一个有效hidden state，共享一次词表投影。

旧缓存长度也可不同：同一batch中可包含续接prefill的请求与首次prefill的请求。
三轴MRoPE由每个请求自己的位置和rope_delta构造，图文请求可和纯文本请求共同计算。

这是padding batch。投影、MLP和递推仍会为padding分配空间或做计算，
因此长度差很大时效率可能下降。`max_num_batched_tokens`仍计算真实安排量；
trace另有`padded_tokens`显示实际补齐规模，例如90/5/5会安排100个有效token，却有270个batch槽。
当前没有实现packed/varlen DeltaNet内核，也不把prefill与decode混在同一轮。

## FlashAttention批量路径的对齐

当前段和历史段仍分别计算并通过LSE合并，但每个分支现在处理整个batch。
历史分支接收二维块表和各请求历史长度，直接读取同一个物理池的对应层。

FlashAttention的矩形因果遮罩按右下对齐。当前KV是右补齐，query在调用前临时左补齐，
从而把短请求的有效query与自己的有效KV正确对齐；结果再转换回右补齐布局。
未缓存历史的行有历史长度0，需要显式排除其历史LSE贡献，避免空cache行的特殊返回值污染结果。
这两个边界都有独立CUDA数值测试。

## 张量并行切分

`tensor_parallel_size=N`启动N个rank，每个GPU执行同一批请求，计算自己负责的模型分片：

| 模块 | 分片方式 |
|---|---|
| Full Attention Q/gate、K、V投影 | 按头切输出；Q与其gate保持配对 |
| Full Attention输出投影 | 切输入，partial output执行all_reduce求和 |
| DeltaNet Q/K/V、z、a、b投影 | 按对应K/V头切分，Q/K/V合并权重分别取本rank部分 |
| DeltaNet深度卷积、A_log、dt_bias | 与本rank投影头/通道一致 |
| DeltaNet输出投影 | 切V头输入，结果all_reduce |
| MLP gate/up | 切中间特征维度 |
| MLP down | 切输入，结果all_reduce |
| 输入embedding、LM Head、各Norm | 复制到每个rank；共享embedding/LM Head权重关系保留 |

行投影的bias只在rank 0加一次。每个rank只保存自己KV头、卷积通道和循环矩阵头的状态；
输出投影求和后，各rank继续持有完整hidden state，进入下一子层。
LM Head当前在每个rank重复计算，采样只发生在rank 0；暂未实现词表并行。

图片只在rank 0预处理和编码。CPU视觉特征、三轴位置及请求计划通过Pipe传给其他rank，
各rank使用本地embedding和相同的视觉特征构造输入。

本步在CPU完整加载文本权重后切分，再移到对应GPU。GPU保存分片，
但每个rank初始化时都需要完整CPU文本权重的临时空间，尚未实现按检查点分片流式加载。
Vision Encoder只在rank 0加载，不做视觉张量并行。

当前要求Q头、KV头、线性注意力K/V头和MLP中间维度均可被N整除。
0.8B模型只有2个KV头，因此目前支持TP=2，TP=4会明确报错；尚无KV头复制策略。

## 进程与状态协议

CUDA使用NCCL，CPU测试使用Gloo，采用spawn启动进程及独立文件rendezvous，避免固定端口冲突。
通信接口依据[PyTorch distributed文档](https://docs.pytorch.org/docs/stable/distributed.html)。
主进程已经有进程组时，启动另一个TP引擎会报错；需先关闭旧引擎。

```
rank 0发送plan → 所有worker验证缓存进度/容量 → 返回确认
              ↓
各rank共同前向（行投影all_reduce）
              ↓
worker暂提交新状态并保留旧元数据；rank 0执行采样和提交
              ↓
成功：finalize，丢弃旧元数据
失败：abort，恢复旧bank指针、KV长度/块表、slot和空闲块队列
```

旧有效线性状态仍在另一bank中，旧KV前缀不被后缀写入覆盖，因此正常的采样/提交异常
可以回滚并重试。完成、取消、抢占也通过同一个协调执行器向所有worker释放状态。
调度器和引擎必须引用同一协调执行器，否则只释放rank 0会导致其他rank的slot泄漏。

collective或进程/通信异常有超时保护；无法完成协调时关闭执行器，需重建引擎，
不承诺进程崩溃后的无中断恢复。关闭入口会释放状态、销毁进程组并回收子进程。
多进程调用必须放在`if __name__ == '__main__':`保护下。

## 公共入口

原Qwen3配置仍进入原`LLMEngine / ModelRunner`；Qwen3.5配置自动进入新引擎。

```python
from nanovllm import LLM, SamplingParams


def main():
    with LLM(
        'models/Qwen3.5-0.8B-reference',
        tensor_parallel_size=1,  # 两张可见GPU时改成2
        max_num_seqs=4,
        max_model_len=512,
        greedy=True,
    ) as llm:
        results = llm.generate(
            ['The capital of France is', 'The capital of Japan is'],
            SamplingParams(max_tokens=8),
            use_tqdm=False,
        )
        print(results)


if __name__ == '__main__':
    main()
```

Qwen3.5公共入口默认BF16、CUDA、分页KV、Flash后端、batching；
完整多模态配置默认加载视觉模块，纯文本使用可传`enable_multimodal=False`节省显存。
CPU或FP32自动选择reference后端，CPU多进程默认Gloo。
`use_tqdm`参数兼容接收，Qwen3.5路径目前不显示进度条；Qwen3路径保留原行为。

Qwen3.5当前始终eager执行，不捕获CUDA Graph。缓存规划使用`cache_budget_bytes`、
`max_requests`和`max_model_len`，并未自动按`gpu_memory_utilization`估算，
显式传该参数时会报错并提示正确选项。该路径默认256-token缓存块。

连续接入可用`llm.add_request()`、`llm.step()`和`llm.is_finished()`。
公共`step`统一返回`([(seq_id, token_ids), ...], num_tokens)`，只包含本轮完成的请求。
`close()`与`exit()`均可重复调用，也支持with上下文和退出清理。

## 图文批次

单条messages或多条conversation列表都可以交给公共`generate`，并可与文本混合：

```python
messages = [{'role': 'user', 'content': [
    {'type': 'image', 'image': '/path/to/image.png'},
    {'type': 'text', 'text': 'Describe the image briefly.'},
]}]
results = llm.generate([messages, 'The capital of France is'], SamplingParams(max_tokens=16))
```

图片预处理、Vision Encoder与位置构造仍复用第十七步的实现。
视频未实现。视觉准备在请求入队前完成；图文端到端计时需要包含这部分。

## 可运行示例

```
# 单卡批量文本
.venv-qwen35-ref/bin/python scripts/run_qwen35_llm.py

# 图片与两个文本请求放入同一批次
.venv-qwen35-ref/bin/python scripts/run_qwen35_llm.py \
  --image /path/to/blue.png --output artifacts/public-mixed-demo

# 需要两张实际可见GPU
CUDA_VISIBLE_DEVICES=0,1 .venv-qwen35-ref/bin/python scripts/run_qwen35_llm.py \
  --tensor-parallel-size 2 --max-num-seqs 4

# 双进程CPU/Gloo数值和生命周期验证
.venv-qwen35-ref/bin/python -m unittest discover -s tests -p 'test_qwen35_distributed.py' -v
```

`cache_stats()`新增`batching`和`tensor_parallel_size`；trace新增`batch_size`和`padded_tokens`。
`scripts/benchmark_qwen35.py`现在默认测批量前向，`--no-batching`可对照旧路径。
第十六步保存的性能数据属于当时的逐请求实现，不能直接当成当前批量/多卡性能。

## 本机验证范围

本机只有一张RTX 3060，实际完成了：

- 真实0.8B、BF16、Flash的双文本batch，输出Paris/Tokyo，与此前固定样例一致。
- 公共LLM入口的真实混合batch：蓝图、France、Japan三个请求共同prefill和decode，分别回答Blue/Paris/Tokyo。
- hook验证整批只调用一次模型、一次embedding及一次各层投影。
- 变长、不同历史、空历史、padding状态隔离、连续加入/退出、图文混合与整批失败重试。
- 真实双进程Gloo：分片模型prefill/decode logits及各头状态与未分片模型对照。
- 双进程协调引擎与公共入口：采样/提交失败回滚、完成后slot复用、图文载荷、抢占、取消和子进程清理。

两张GPU的NCCL测试已提供，当前机器不满足条件而跳过；尚无实际双GPU数值与性能结果。
公共混合batch报告位于`artifacts/qwen35-public-batch-multimodal/report.json`，结束后所有slot和KV块均归还。

批量尺寸和TP归约会改变浮点运算顺序，不保证与逐请求结果逐位相同；
尤其BF16候选分数接近时，greedy选择可能变化。测试区分数值误差和固定样例的token一致性。
`cache_stats()`当前报告rank 0本地数据，`cache_budget_bytes`按每个rank的本地头数规划；
没有自动汇总多卡峰值，也不包括模型权重和padding激活等临时内存。
控制消息目前携带完整token历史和CPU视觉载荷，decode IPC仍有精简空间。

本轮完整回归共119项：118项通过，1项双GPU NCCL条件测试跳过。
公共`LLM.generate()`真实混合批次记录另见`artifacts/qwen35-public-entry-batch/report.json`：
模型调用的输入形状依次为`[3,90]`、`[3,1]`、`[3,1]`、`[3,1]`，
证明整个批次每轮共享一次模型调用；结束后活跃slot和KV块均为0。

后续进展：第十九步已合并投影、切分词表、去除token padding并精简IPC，见[qwen35-packed-projections-vocab-ipc.md](qwen35-packed-projections-vocab-ipc.md)。本节padding/词表复制/完整历史消息描述的是第十八步版本。
