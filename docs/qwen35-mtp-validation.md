# 贪心 MTP 原型验证

`speculate` 以目标模型最后一个位置的隐藏状态和错开一位的 token 嵌入驱动 DraftHead。目标模型同时验证当前 token 与提案，得到核对 token 和额外 token。接受时提交两步分支，拒绝时丢弃分支，从旧快照只重算当前 token。这里依赖目标模型返回新状态，旧的卷积、递推和完整 KV 不被原地覆写。这种引用快照不能直接用于原地修改分页池的执行路径。

```bash
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD \
  .venv-qwen35-ref/bin/python scripts/verify_qwen35_mtp.py --repeat 5 \
  > artifacts/resume/mtp5.json
```

在 RTX 4090 D 的第 0 张卡上，Qwen3.5-0.8B BF16，每次单条生成，6 个中英文、代码和数字提示，每条最多 16 个 token。两条路径先各预热一次，随后交替运行顺序。5 轮共 30 次比较，逐 token 全部一致。每轮 41 次接受、12 次拒绝，接受率 77.36%。重复相同提示只用于计时，独立输入仍为 6 条。

平均加速比 1.136×，P50 为 1.120×，P95 为 1.185×。比值为同一轮逐 token 目标模型总耗时除以 MTP 总耗时。加载 DraftHead 后 CUDA 常驻分配增加 39.01 MiB。两条计时路径都保留 DraftHead，首次加载不计入耗时。对照为同一未分页目标模型的 eager 贪心循环。不能由此推断相对于 packed Flash、批量服务或 TP=2 的收益。当前入口要求单卡、空闲引擎与文本输入。
