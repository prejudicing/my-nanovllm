# Qwen3.5 混合架构适配路线

按教学方式逐模块实现。先完成 Qwen3.5 的纯文本混合架构，再扩展缓存压缩和多模态。暂不实现投机解码。

## 当前起点

- GPU：RTX 3060，12 GiB。模型候选为 Qwen/Qwen3.5-0.8B；这是初步选择，需实测运行显存。
- 本地只有 Qwen3-0.6B 权重。
- Transformers 4.57.6 不包含 `transformers.models.qwen3_5`；现有依赖要求 `<5`，需要在独立环境中验证支持 Qwen3.5 的版本，然后锁定兼容组合。
- ModelRunner 直接构建 Qwen3ForCausalLM，配置和缓存分配目前按 Qwen3 全注意力架构设计。
- 现有工作区有未提交的学习注释和环境修改，后续改造应保留这些内容和原 Qwen3 路径。

## 逐步实现与验收

1. 配置与权重摸底：区分顶层多模态配置、text_config、vision_config；读取 layer_types；列出权重名称和形状。先不加载整个模型，不升级现有环境。
   验收：对照官方配置，准确列出层类型和尺寸，明确权重映射需求。
2. 建立参考基线：在独立环境验证官方文本模型加载，固定模型修订、依赖、token 输入和生成设置。
   验收：保存短输入的 logits 和逐层隐藏状态作为比对依据；记录实际显存。随机采样文本不能代替数值校验。
3. 实现模型算子：先用易读参考计算实现归一化、位置编码、门控 Full Attention、Gated DeltaNet 与卷积状态，再接入现有线性层。
   验收：逐模块、逐层与参考实现对齐；比较整段 prefill 与逐 token 执行的最终状态和 logits。误差容限根据精度和参考结果确定。
4. 接入单请求生命周期：区分 Full Attention KV 块池和 recurrent/conv 状态池，配置模型入口、权重加载和显存预算。先单 GPU、enforce_eager=True。
   验收：连续生成正确；结束、异常或取消时回收状态；Qwen3 原路径仍能运行。
5. 接入调度：变长 batch、状态 slot 映射、分块 prefill、前缀复用规则、抢占重算。KV 前缀命中不能自动代表循环状态也可复用，未实现状态快照前应禁用不安全的复用。
   验收：批量与单请求结果对齐；分块与整段 prefill 对齐；抢占恢复对齐；请求之间状态隔离；引用计数和状态 slot 无泄漏。
6. 建立性能基线：记录模型、GPU、依赖、输入/输出长度、并发和预热条件；测量 TTFT、TPOT、吞吐、各类缓存占用与峰值显存。
   验收：明确 TTFT 的计时起点、TPOT 的计算口径，保存可复现命令和原始结果。
7. 实现 Full Attention KV 压缩：先分开逻辑 token 位置与实际 KV 存储长度，再加入可开关的保留策略和压缩回收。
   验收：关闭压缩时退化到基线；启用时同时测量质量、块回收、压缩耗时及延迟变化。预分配缓存池的总显存不一定下降，应区分有效块占用与进程显存。
8. 扩展视觉输入：processor、Vision Encoder、视觉特征注入及多模态位置编码。
   验收：对照官方实现测试文本与图像组合输入。
9. 按证据优化：参考实现正确后，逐步替换高效内核；随后学习并接入 CUDA Graph、多 GPU TP、必要时 FP8 权重加载。
   验收：每项优化单独验证正确性和性能，不提前声称支持尚未验证的组合。

## 第一课：先识别配置层级

已新增独立检查工具 `scripts/inspect_qwen35.py`，只使用 Python 标准库，不需要升级 Transformers。当前已经下载官方 0.8B 的配置到 `models/Qwen3.5-0.8B/config.json`，尚未下载权重。

```bash
.venv/bin/python scripts/inspect_qwen35.py models/Qwen3.5-0.8B/config.json
```

新环境可下载配置后检查（已有文件不会覆盖）：

```bash
.venv/bin/python scripts/inspect_qwen35.py models/Qwen3.5-0.8B/config.json --download-config
```

工具输出逐层类型、头维度、位置编码参数、配置 SHA256，以及单 GPU Full Attention KV 块大小。本配置按 BF16、每块 256 token 计算：每个 Full Attention 层的 K+V 块为 512 KiB，6 层合计为 3 MiB。该数值不含 18 层线性注意力的循环/卷积状态，不能当成模型总缓存占用。后续参考结果需额外固定权重修订和依赖。

原 Qwen3 通常直接访问 `config.hidden_size`；Qwen3.5 完整检查点的文本字段位于 `text_config` 中，视觉字段位于 `vision_config` 中。

Qwen3.5-0.8B 官方配置目前给出的文本层为 24 层，其中 18 层 linear_attention、6 层 full_attention。后续实现应以所选检查点的 `layer_types` 为准，不硬编码比例。

- linear_attention：管理卷积状态与循环状态，不能沿用逐历史 token 增长的 KV 块假设。
- full_attention：管理分页 KV，并实现该架构要求的输出门控等细节。

因此不能只把 Qwen3 的配置或模型名称替换成 Qwen3.5；还要调整模型构建、权重映射、缓存类型与请求生命周期。

## 参考资料

第二步已完成权重名称和形状检查，详见 [qwen35-weights.md](qwen35-weights.md)。该步骤只读取文件头，不加载模型。

第三步已在独立参考环境下载固定检查点并运行官方纯文本模型，详见 [qwen35-reference.md](qwen35-reference.md)。已经保存 FP32/BF16 的隐藏状态、logits 和状态快照；发现参考版本的多 token 分块续段限制，不能将该路径直接作为正确性目标。原 nano-vllm 模型入口仍未改动。

第四步已实现两种独立归一化算子，详见 [qwen35-norm.md](qwen35-norm.md)。CPU/CUDA 随机输入及检查点 79 个文本 Norm 权重已与官方实现对齐；暂不融合、不接入模型。

第五步已实现纯文本 default RoPE 与 partial rotary，详见 [qwen35-rope.md](qwen35-rope.md)。支持展平/批量的 GQA 头布局，CPU/CUDA、FP32/BF16、长位置与未旋转尾部已验证；多模态位置构造尚未实现。

第六步已实现单卡Full Attention参考层，详见 [qwen35-attention.md](qwen35-attention.md)。已验证Q/gate头内拆分、GQA、输出门控、因果遮罩及简单KV续接，真实6层参数已对齐。分页缓存、多GPU和ModelRunner接入尚未实现。

第七步已实现因果深度卷积与单/多token卷积状态续接，详见 [qwen35-conv.md](qwen35-conv.md)。18个线性注意力层的Prefill卷积状态已与官方FP32快照对齐；循环状态更新尚未实现。

第八步已实现可读的Gated DeltaNet循环状态递推，详见 [qwen35-delta.md](qwen35-delta.md)。与官方recurrent/chunk算子及18层真实Prefill循环状态进行了对照；下一步组合完整线性注意力层。

第九步已组合完整单卡Gated DeltaNet参考层及双状态接口，详见 [qwen35-linear-attention.md](qwen35-linear-attention.md)。真实18层的Prefill/Decode输出和状态已对照验证，支持自己的多token状态续接；BF16采用显式保留A_log和门控Norm为FP32的策略。完整Decoder及端到端模型尚未组合。

第十步已组合完整单卡纯文本模型并提供独立生成入口，详见 [qwen35-text-model.md](qwen35-text-model.md)。已加载320个文本参数，完成FP32逐层隐藏状态/logits及自己的分块续接对齐，并建立同策略BF16诊断基线。原LLMEngine仍未接入Qwen3.5，请求状态池和调度集成是下一阶段。

第十一步已实现按seq_id管理状态对象的slot管理器与独立请求执行器，详见 [qwen35-request-state.md](qwen35-request-state.md)。验证了交错请求、分块、Decode、释放重算及整轮失败时的状态不提交；当前逐请求执行，不是GPU预分配状态池或变长批量算子，原调度器生命周期钩子尚未接入。

第十二步已新增Qwen3.5参考调度器及引擎，将完成、取消、显式抢占与状态释放接入统一生命周期，详见 [qwen35-engine.md](qwen35-engine.md)。真实双请求分块Prefill/Decode与释放已运行验证。该路径独立于原Qwen3引擎，尚未实现GPU字节预算、物理缓存池和融合batch计算。

第十三步已实现混合缓存字节规划与双缓冲线性状态张量池，详见 [qwen35-cache-pool.md](qwen35-cache-pool.md)。预算可降低有效请求容量；卷积/循环状态已预分配并接入释放、复用和提交失败回滚。Full Attention仍使用动态KV；逻辑预算不等于总显存上限，分页KV与融合batch尚未实现。

第十四步已实现可选分页Full Attention KV池及块表参考读取，详见 [qwen35-paged-kv.md](qwen35-paged-kv.md)。物理块分配、增量后缀提交、释放复用与混合状态失败回滚已接入独立引擎。当前Attention仍按块表重建连续历史后计算，尚未接入直接分页读取的高效算子，也没有跨请求前缀共享或融合batch。

第十五步已接入可选FlashAttention后端，详见 [qwen35-flash-attention.md](qwen35-flash-attention.md)。历史KV通过块表直接读取，当前段单独计算并以LSE合并；未提交结果只持有新KV后缀，保留整轮失败重试机制。已验证CUDA半精度、分块/Decode和真实0.8B数值对照；仍逐请求执行，尚无端到端性能基准或融合batch。

第十六步新增离线性能基准，详见 [qwen35-benchmark.md](qwen35-benchmark.md)。固定工作负载、独立进程、预热、交替后端顺序与重复实验已接通，报告TTFT/TPOT/吞吐、PyTorch显存峰值及物理块占用；保留原始时间戳、输出和环境指纹。该基准仍测量逐请求参考引擎，不代表在线服务或融合batch性能。

第十七步已接入静态图片+文本多模态推理，详见 [qwen35-multimodal.md](qwen35-multimodal.md)。新增Vision Encoder及153个视觉参数加载、图片预处理包装、特征注入和三轴interleaved MRoPE；通过独立Qwen35Engine支持分块、Decode、抢占重算与释放，已对照官方真实图文结果。尚无视频、音频、跨请求融合batch或原LLM入口的自动分派。

第十八步已接入变长padding batch、单机张量并行及公共LLM配置分派，详见 [qwen35-batching-tp-llm.md](qwen35-batching-tp-llm.md)。模型投影/MLP/LM Head共享批量前向，GPU使用NCCL、CPU测试使用Gloo；公共入口支持文本与messages混合输入。单卡真实混合batch和双进程CPU数值/状态协议已验证；双GPU NCCL测试因本机只有一张卡而未实测。

第十九步完成物理合并投影、Embedding/LM Head词表并行、全层无padding变长批量及step-v2精简IPC，详见 [qwen35-packed-projections-vocab-ipc.md](qwen35-packed-projections-vocab-ipc.md)。CUDA卷积/DeltaNet按序列边界执行，Flash采用varlen/paged接口；单卡真实混合batch与双进程Gloo（含非整除词表和回滚）已验证，双GPU NCCL仍需两卡机器。

- https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
- https://huggingface.co/docs/transformers/model_doc/qwen3_5

本文件是实施计划，不代表上述功能已经实现或验证。

第二十步已接入双长度管理、周期性压缩、单卡 Decode CUDA Graph、FP8 文本权重分片反量化与独立 MTP 原型。详见[实现与实验报告](qwen35-compression.md)。
