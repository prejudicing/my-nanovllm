# 基于 nano-vLLM 的 Qwen3.5 Hybrid 推理与动态 KV Cache 压缩引擎

## 简历建议稿

- **混合架构适配**　分离 Gated DeltaNet 与 Full Attention 执行路径，按请求分配和回收卷积、递推状态槽，分别维护逻辑 Token 进度和物理 KV 长度，验证分块 Prefill、Decode、抢占重算及双卡 CUDA Graph 重放的一致性。
- **推理能力扩展**　接入图文消息、Vision Encoder 特征注入和 Interleaved MRoPE，实现分块 FP8 权重加载与 TP 分片反量化，开发含草拟、验证、接受与拒绝、状态回滚的单请求 MTP 原型。
- **动态 KV 压缩**　按最新 Query 的注意力得分逐层、逐 KV 头筛选历史位置，保留最近窗口。用 Triton 直接读取分页历史并批量写入新页，16 个请求同时触发时，单步压缩平均耗时从 12.06 ms 降至 2.40 ms。
- **性能评估**　在双 RTX 4090 D 上以 BF16 运行 Qwen3.5-0.8B。两条 8192+16 请求下，含暂存页的 KV 峰值由 198 降至 114 MiB，下降 42.42%，TPOT 增加 0.23%。两卡合计 512 MiB 缓存预算、最大逻辑长度 16384 时，满批活跃请求上限由 2 提升至 4。

## 证据与边界

| 结论 | 验证范围 |
|---|---|
| [混合架构与对照](qwen35-phase1.md)、[双卡 Graph](qwen35-tp-graph.md) | 0.8B 分块执行与 HF 短提示输出一致。图重放后测试写页异常、重试和抢占。未覆盖进程崩溃恢复。 |
| [图文输入](qwen35-multimodal.md)、[FP8](qwen35-fp8-validation.md)、[MTP](qwen35-mtp-validation.md) | 图文使用单卡验证。FP8 使用本地转换的 E4M3 文本检查点，反量化后 BF16 推理。MTP 为单卡贪心原型。 |
| [压缩微基准和双卡性能](qwen35-paged-compression.md) | 16 路是单卡算子微基准。双卡正式吞吐关闭 Graph，Decode 吞吐由 149.60 变为 147.07 token/s。并发是在固定预算下测得，不能外推到整卡服务极限。 |
| [检索质量](qwen35-needle.md) | 上述逐层压缩配置下，双卡 Needle 由 32/32 降至 20/32，LongBench 英文段落检索子集由 29/32 降至 17/32。未达到低精度损失目标，不写“近乎无损”。 |
| [4B 对照](qwen35-4b.md) | 双卡 4B 使用另一套预算，PyTorch 每卡分配峰值下降 17.18%。该数字不能套用到 0.8B。 |
