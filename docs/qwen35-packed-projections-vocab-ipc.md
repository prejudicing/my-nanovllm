# 第十九步：合并投影、词表并行、无padding批量与精简IPC

本步完成四项优化，并默认接入`Qwen35Engine`及公共`LLM`入口。
原Qwen3分派路径保持不变。新路径保留旧的未合并和padding实现用于对照。

## 1. 物理合并投影

加载检查点和TP切分后，`fuse_projections()`将权重真正合并存储：

| 位置 | 原投影 | 合并后 |
|---|---|---|
| Full Attention | q_proj、k_proj、v_proj | qkv_proj |
| Decoder MLP | gate_proj、up_proj | gate_up_proj |
| DeltaNet辅助输入 | in_proj_z、in_proj_a、in_proj_b | in_proj_zab |

DeltaNet原有`in_proj_qkv`及Vision Encoder原有`qkv`已经是合并投影，继续保留。

每轮对合并权重执行一次Linear，再按各子投影宽度拆输出；不会每轮重新cat权重。
Full Attention的Q中本来就包含头内交错的Q/gate，合并时保持其内部顺序。
TP先分别切出每个子投影的本地部分，再合并，不能直接将全局拼接矩阵一刀切半。

HF检查点仍按原名称严格加载。合并后的本地全量state_dict也可由loader拆回原参数，
测试覆盖bias、数值、重复/缺失检查以及保存后重载。初始化顺序是：

```
完整CPU权重加载（TP路径）→ 按rank切分 → 移动到设备 → 物理合并 → 创建执行器
```

`fused_projections=False`可在新建引擎时关闭合并，用于数值对照。
此选项不会拆开一个已经合并过的模型对象。

## 2. Embedding和LM Head词表并行

设全局词表有129个token，TP=2，则每个rank分配65行：

```
rank 0：全局ID 0～64
rank 1：全局ID 65～128，末尾补一个无效权重行
```

这只是权重行补齐，不是token序列padding。无效词表行不会参与最终采样。

Embedding时，每个rank只查自己范围内的token，其他token位置输出0；
一次all_reduce后，各rank得到完整hidden向量。

LM Head时，每个rank仅计算自己的词表logits。通过gather仅在rank 0拼成完整词表并裁掉无效行，
rank 0执行温度采样或greedy。其他rank只暂留本地logits，供执行器完成本轮状态流程。
输入/输出权重共享的检查点在每个rank共享同一个本地Parameter，不重复保存两份词表权重。
非共享权重也支持。前向和decode已用真实双进程Gloo对照完整模型，包含129这种非整除词表。

Embedding和LM Head的GPU常驻权重现在按词表切分；Norm仍复制。
当前仍是在每个rank的CPU上完整加载后切分，并非流式分片加载，CPU初始化峰值尚未优化。

## 3. 所有层使用无padding变长输入

旧padding路径对长度90、5、5构造`[3,90]`，实际有270个token槽。
新路径直接拼成`[100]`，用累计边界描述三条请求：

```
input_ids = [A的90个token | B的5个token | C的5个token]
cu_seqlens = [0, 90, 95, 100]
hidden = [100, hidden_size]
```

Embedding、Norm、投影、MLP和LM Head只处理真实token。
每个请求仍有独立的缓存进度和conv/recurrent/KV状态。
最后用`cu_seqlens[1:]-1`选择各请求末尾hidden，共享词表投影。

Full Attention：

- 当前段由`flash_attn_varlen_func`按累计边界计算因果Attention。
- 历史段按块表直接读取分页KV，再用LSE与当前段结果合并。
- 全部请求本轮长度为1时，直接形成自然的`[B,1,H,D]`，调用`flash_attn_with_kvcache`。
  这里每一行都有效，没有token补齐；也避免依赖FA2 varlen单query/GQA的特殊LSE布局。
- 空历史行明确排除历史LSE贡献，保持请求隔离。

本地固定版本FlashAttention 2.8.3.post2在dropout=0时，虽然通过`return_attn_probs=True`
请求LSE，但不分配诊断概率矩阵。源码和实测已经核对，代码也检查诊断张量必须为空。
接口依据[FlashAttention官方源码](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)。
版本行为变化时会报错，避免默默引入大概率矩阵。

DeltaNet：

- 共享一次投影，得到所有真实token的Q/K/V和门控输入。
- CUDA卷积内核根据token所属请求及累计边界选择本请求输入或旧卷积状态，不读到相邻请求。
- CUDA递推内核每个程序处理一个请求的一组头状态，循环次数是该请求的真实长度。
- 卷积最后K个输入从真实结束位置保存；循环矩阵始终FP32，旧状态不被原地覆盖。
- CPU提供不补齐的逐段参考实现，投影和MLP仍共享。

CUDA递推是可读的Triton逐token循环，尚未实现FLA式chunk并行算法，不能据此宣称达到成熟内核的性能。
状态固定大小张量以及特征维度的内核分块不属于token序列padding。
`reference` Attention也按各请求真实长度计算，作为FP32和CPU对照。

三轴MRoPE支持拼接布局`[3,total_tokens]`，图片特征只注入对应的拼接偏移，
无需把图文请求恢复为等长矩阵。

## 4. 多进程只传本轮输入

原控制消息包含整条token历史和完整CPU视觉载荷。新协议`step-v2`发送：

| 阶段 | 消息内容 |
|---|---|
| Prefill | 本轮安排的token、逻辑计数、本段三轴位置、本段需要的图片特征和rope_delta |
| Decode | seq_id、最新token、逻辑长度和缓存进度 |

worker只保存每请求的rope_delta及自己的模型缓存，不保存整条token历史或完整图片特征。
Decode位置从缓存的delta和本轮绝对位置重建。请求完成、取消、抢占时清除元数据；
重算prefill会重新登记。只有主进程保留完整token历史和视觉特征，以便重新调度与抢占重算。

worker使用只提供本轮绝对位置切片的`StepSequence`，因此执行器不依赖本地完整历史。
测试用10万个历史token构造decode消息，确认消息仅含最新一个token、没有图片载荷，
pickle消息小于250字节（单请求固定用例；具体字节数随版本和计数大小略变）。

通信仍使用Pipe，保留plan预检、execute、finalize/abort协议以保障状态一致性，
不是改成共享内存或取消确认。失败回滚同时恢复模型状态元数据与rope_delta登记。
双进程测试覆盖分块图文prefill、采样/提交失败重试、抢占重算、取消与slot复用。

## 默认开启与对照选项

```python
from nanovllm import LLM, SamplingParams

# 单卡；两张可见GPU时tensor_parallel_size=2，脚本需main保护。
with LLM(
    'models/Qwen3.5-0.8B-reference',
    max_num_seqs=4,
    max_model_len=512,
    tensor_parallel_size=1,
    fused_projections=True,
    packed_batching=True,
    greedy=True,
) as llm:
    outputs = llm.generate(['The capital of France is', 'The capital of Japan is'],
                           SamplingParams(max_tokens=4))
```

`batching=False`回到逐请求；`packed_batching=False`使用旧padding batch；
`fused_projections=False`使用原投影。词表并行随TP自动启用。
`cache_stats()`会记录这几个模式、本地/全局词表大小及通信协议。

基准脚本现在支持：

```
# 新的packed+合并投影路径
.venv-qwen35-ref/bin/python scripts/benchmark_qwen35.py --output artifacts/new-packed-bench

# 对照padding batch和独立投影
.venv-qwen35-ref/bin/python scripts/benchmark_qwen35.py \
  --padded-batching --no-fused-projections --output artifacts/old-padding-bench
```

历史trial配置缺少新开关时，worker按旧的padding/未合并方式解释，不改写旧结果的含义。
旧报告不能当作新路径的性能数据。

## Triton开发头文件

本机系统Python没有`Python.h`。参考环境安装脚本现在检测头文件，缺失时使用uv管理的同ABI Python，
重建独立参考环境并复用原环境的PyTorch/CUDA包。本轮参考环境为Python 3.12.15，
依赖仍按原清单固定；原`.venv`未被重建或升级。

```
bash scripts/setup_qwen35_reference.sh
```

首次CUDA调用需要编译Triton内核；请使用该参考环境运行。已有系统开发头文件时可继续使用系统解释器。

## 验证与限制

专项测试覆盖：物理合并及bias、合并检查点重载、模型输入确实为一维、禁止token padding、
多序列卷积与循环状态隔离、FP32/FP16/BF16 CUDA递推对照、GQA和空历史LSE、
精简消息、权重共享/非共享及非整除词表、双进程状态回滚和图文重算。

真实0.8B的图片+两个文本请求保持Blue/Paris/Tokyo回答，prefill真实token量为100，
对应旧padding规模270；结束后全部状态slot和KV块归还。
本机只有一张GPU，双GPU NCCL条件测试仍跳过，多卡词表通信实际验证使用CPU/Gloo。
未提供新路径的长上下文、多卡性能或通用精度保证。

本轮完整回归共126项：125项通过，双GPU NCCL条件测试因单卡跳过。
公共入口的最终混合批次报告位于`artifacts/qwen35-packed-four-optimizations/report.json`：
模型输入形状为`[100]`、`[3]`、`[3]`、`[3]`，QKV、gate/up和z/a/b合并投影各调用4次，
回答仍为Blue/Paris/Tokyo，结束后活跃slot和KV块均为0。
另运行了`artifacts/qwen35-packed-benchmark-smoke`用于验证新基准开关与独立进程流程；
单轮短输入结果不构成性能提升结论。
