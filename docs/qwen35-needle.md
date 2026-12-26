# Needle 压缩诊断与跨层选取实验

## 问题与判据

Qwen3.5-0.8B 有 6 个 Full Attention 层，零基编号为 3、7、11、15、19、23。每层有 2 个 KV 头。上一轮单卡的压缩配置在 32 条重复背景 Needle 上只答对 19 条。我们要区分三个情况。

1. 当前压缩还没读到密码。
2. 密码已经读入，但还在强制保护的最近窗口内。
3. 密码进入历史区，部分或全部数字在某层某头被筛掉。

[追踪脚本](../scripts/trace_qwen35_needle.py)只在单卡、单请求、无抢占、关闭 Graph 的诊断中使用。脚本在输入中唯一匹配数字 token，记录其从 0 开始的逻辑位置。答案和位置只传给诊断器，选择算法无法访问。每次压缩拿到实际 Top-K 后，诊断器重建一张 `[层, KV 头, 物理位置]` 的逻辑位置表。先接上本次新增位置，再按各头入选下标 gather，最后接回最近窗口。已经丢弃的旧位置不会被下一轮后缀重新引入。

JSON 中每个事件的 `logical_end` 为已处理的逻辑长度，`retained[层序号][本地头号][数字序号]` 分别用 −1、0、1 表示未读到、已淘汰、仍保留。层序号通过顶层 `layers` 映射到模型层号。统计完整保留率时，要求密码最后一位已经离开最近窗口。追踪需要同步到 CPU，不能用于测量延迟。

## 第一次定位

使用 BF16、packed Flash、Triton 分页压缩，每步最多 512 个 Prefill token，keep=3072、recent=512、interval=1024、pool_width=7。首次压缩在逻辑长度 4096，第二次在 5120。32 条原策略输出与上一轮单卡逐条相同。

下表统计同一层有多少个“样本与 KV 头”的组合保留了完整的五位密码。第一次有 19 条样本满足统计条件，分母为 38，第二次为 25 条，分母为 50。

| 逻辑长度及策略 | 层 3 | 层 7 | 层 11 | 层 15 | 层 19 | 层 23 |
|---|---:|---:|---:|---:|---:|---:|
| 4096，逐层独立 | 36/38 | 0/38 | 0/38 | 21/38 | 38/38 | 34/38 |
| 5120，逐层独立 | 48/50 | 0/50 | 0/50 | 27/50 | 50/50 | 43/50 |
| 5120，跨层最大值 | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 | 49/50 |
| 5120，跨层排名 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 | 50/50 |

样本 0、1 在两次压缩后的数字保留掩码完全相同，前者回答 72519，后者只回答 7，正确答案为 72646。仅数保留头数无法判定回答是否正确。表中 0/38 表示没有一个头完整保留全部数字，个别数字仍可能存在。跨层共享会强制同一头在各层选相同位置，因此六列相同是策略的直接结果，不能将其算作六份独立证据。

## 选取规则与代价

以下参数均可加入引擎的 `compression` 字典，默认行为保持不变。各实验只改变一项。

| 参数 | 默认值 | 行为 |
|---|---|---|
| `sink` | 0 | 在 keep 内保留最开始的若干位置，挤占等量历史 Top-K 名额 |
| `observation` | 1 | 使用当前请求本轮后缀的最后 W 个 Query，最多取 recent 个。后缀不足时缩短窗口，单步 Decode 仍取 1 个 |
| `layer_selection` | `independent` | 每个请求、层和 KV 头独立选择 |
| `layer_selection="max"` | 可选 | 每层将平滑后的历史分数归一化，取各层对应位置的最大值，再为同一头选择共享位置 |
| `layer_selection="rank"` | 可选 | 各层分数从高到低稳定排序，先按跨层最好名次选取，同名次优先平均排名更靠前的位置 |

多 Query 在 softmax 前屏蔽每个 Query 之后的位置，然后平均观察窗口和 GQA 组的概率。评分工作区随 W 增大。排名方案需要完整排序和额外索引张量，不能沿用旧版的耗时结论。

两种跨层方案都从首次压缩开始保持各层位置对齐。每个请求、每个 KV 头仍独立，TP 各 rank 在本地完成。共享的是位置，各层仍各自存储 K、V。逐层独立压缩后的物理位置可能指向不同逻辑 token，不能在已有这种历史的请求中途直接切换到跨层聚合。

## 单卡结果与反例

重复背景沿用同一句英文重复 750 次的原始测试。自然背景从 LongBench 的 passage_retrieval_en 按原始长度升序取第 33–64 条，各取前 6000 个 token，在相同的 32 个相对深度插入密码。前者按字符切分，后者按 token 切分，实际位置见逐样本报告。自然背景实验仍然问密码，另行评测的 LongBench 任务要求找出段落编号。

| 策略 | 重复背景 Needle | 自然背景 Needle |
|---|---:|---:|
| 未压缩 | 32/32（上轮） | 32/32 |
| 逐层独立 | 19/32 | **27/32** |
| 保护开头 4 个位置 | 19/32 | 未测 |
| 观察最近 8 个 Query | 13/32 | 未测 |
| 跨层最大值 | **32/32** | 21/32 |
| 跨层排名 | **32/32** | 24/32 |

背景一换，各层的保留分布也变了。自然背景第二次压缩后，独立选择时第 7、11 层分别完整保留 29/50、43/50。跨层最大值把所有层统一为 27/50，排名方案为 34/50。共享可能抹去原本有用的层间差异。两个背景使用了相同密码和深度，这些是开发集上的对照，未证明可以泛化。默认继续逐层独立选择，要求准确检索时优先关闭压缩。

## 双卡对照

两张 RTX 4090 D，TP=2。前两列为同一组检索题，后两列来自单独的 8192+16 负载和容量探测。每卡 256 MiB 缓存预算。共享设备的计时结果不用于正式性能结论。

| 方案 | 重复背景 Needle | LongBench 英文段落检索 | 含暂存页峰值 | 活跃槽位峰值 |
|---|---:|---:|---:|---:|
| 未压缩 | 32/32 | 29/32 | 66 块 | 2 |
| 逐层独立（上轮） | 20/32 | 17/32 | 38 块 | 4 |
| 跨层最大值 | 32/32 | 10/32 | 38 块 | 4 |

本轮未压缩的 64 条输出逐条与上轮一致。相对逐层独立，跨层最大值修复了 12 条重复背景 Needle，但段落检索中 8 条由对变错，仅 1 条由错变对。后一项为 LongBench 最短 32 条英文段落检索子集，不能代表全量。排名方案尚未做双卡段落检索对照。

本机证据包为 `artifacts/round2/results.zip`。双卡未压缩记录取自 dual.json 的 baseline，压缩组独立重跑见 dual-shared.json。早期报告里的 share_layers=true 对应最终配置 layer_selection=max，false 对应 independent。排名实验通过最终接口重跑，输出文件以 verify-rank 开头。回归 150 项通过，0 跳过。

## 复现

在项目根目录执行。数据集下载方式见[原压缩实验](qwen35-compression.md)，脚本检查压缩包 SHA-256。下面使用新目录，避免覆盖既有数据。

```bash
export PYTHONPATH=$PWD OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0,1
p=.venv-qwen35-ref/bin/python
d=artifacts/needle-new
mkdir -p "$d"
for strategy in independent max rank; do
  "$p" scripts/trace_qwen35_needle.py --layer-selection "$strategy" \
    --output "$d/repeat-$strategy.json"
  "$p" scripts/trace_qwen35_needle.py --layer-selection "$strategy" \
    --background-archive artifacts/longbench.zip --output "$d/natural-$strategy.json"
done
"$p" scripts/trace_qwen35_needle.py --sink 4 --output "$d/sink4.json"
"$p" scripts/trace_qwen35_needle.py --observation 8 --output "$d/w8.json"
"$p" scripts/trace_qwen35_needle.py --no-compression --background-archive artifacts/longbench.zip \
  --output "$d/natural-off.json"
"$p" scripts/eval_qwen35_compression.py --tp 2 --compression-backend triton \
  --layer-selection max --samples 32 --trials 1 --length 8192 --keep 3072 \
  --recent 512 --interval 1024 --longbench artifacts/longbench.zip --output "$d/dual.json"
```

双卡脚本用 `--only baseline` 或 `--only compressed` 可以单独运行一组。单卡追踪脚本会把每个头的选取结果同步到 CPU，双卡评测则直接比较回答和分配情况，不记录逐头位置。当前没有双卡逐头轨迹，不能据此确定上一轮单卡与双卡输出差异的根因。
