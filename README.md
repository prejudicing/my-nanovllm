<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

### 本地学习环境（uv）

仓库的 uv 配置使用 Linux/WSL x86_64、Python 3.10–3.12、PyTorch 2.8（CUDA 12.8）以及匹配的 FlashAttention 官方预编译包。

```bash
uv sync --locked
./run_example.sh
```

示例优先读取仓库下的 `models/Qwen3-0.6B`，也可以通过 `--model /模型目录` 指定权重路径。启动脚本默认预留桌面显存，并缩小 prefill 预算。

Triton 首次运行需要 C 编译器和对应 Python 版本的开发头文件。当前机器的 Python 3.12 头文件已放在 `.venv/python-dev`，启动脚本会自动使用；新机器需安装对应的 Python 开发包（Ubuntu Python 3.12 可安装 `python3.12-dev`）。

在 IDE 中选择 `.venv/bin/python` 后，可以跳转到已安装的 FlashAttention Python 接口源码。

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)


## Qwen3.5：批量、图片输入与张量并行

[双 A800 官方 vLLM 对照](docs/qwen35-official.md)记录 Qwen3.5-4B 的吞吐、活跃 KV 页和满批容量。另见[双卡 Graph 与压缩验收](docs/qwen35-a800.md)。

[项目总结与实测边界](docs/qwen35-resume.md)汇总四项项目成果。[开发日志](docs/qwen35-dev-log.md)按轮次记录问题复现、排查过程、修复验证与遗留事项。

本地 Qwen3.5 检查点现在可通过 `from nanovllm import LLM` 自动选择新引擎，支持文本/静态图片输入、连续调度、变长批量前向与可选单机 TP。请使用独立参考环境：

```bash
bash scripts/setup_qwen35_reference.sh
.venv-qwen35-ref/bin/python scripts/run_qwen35_llm.py
# 两张可见 GPU 时：添加 --tensor-parallel-size 2
# 图文混合批次：添加 --image /path/to/image.png
```

实现与验证范围见 [批量、TP 与公共入口说明](docs/qwen35-batching-tp-llm.md)。已完成[双 RTX 4090 D 的 NCCL 正确性和回滚测试](docs/qwen35-phase1.md)。原 Qwen3 配置继续使用原引擎。

Qwen3.5优化路径现默认启用合并投影和无padding变长批量；TP模式同时切分Embedding/LM Head词表，decode控制消息仅传本轮输入。详见[第十九步实现说明](docs/qwen35-packed-projections-vocab-ipc.md)。

Qwen3.5 现可选周期性 KV 压缩、[单卡与双卡 Decode CUDA Graph](docs/qwen35-tp-graph.md)、块量化 FP8 文本权重加载，以及独立的贪心 MTP 原型。参见[使用方法、实验结果与限制](docs/qwen35-compression.md)。

新增[4B 双卡验证](docs/qwen35-4b.md)、[双卡分页压缩与检索实测](docs/qwen35-paged-compression.md)、[FP8 分片加载验证](docs/qwen35-fp8-validation.md)和[单卡 MTP 对照](docs/qwen35-mtp-validation.md)。压缩默认保留参考路径，使用 `compression` 字典的 `backend="triton"` 可启用批量直接写页。

[Needle 逐层诊断与跨层选取实验](docs/qwen35-needle.md)记录了重复背景和自然段落下的相反结果，默认保留逐层独立选择。
