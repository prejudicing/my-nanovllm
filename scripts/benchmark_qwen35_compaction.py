"""同一 Decode 步骤同时触发多个请求。计时从选取到新页发布，不含构造历史。"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.qwen35_compression import Compression
from nanovllm.layers.qwen35_paged_kv import Qwen35KVDelta, Qwen35PagedKVPool
from nanovllm.utils.qwen35_benchmark import distribution


@torch.inference_mode()
def run(batch, repeat):
    # 0.8B 全部 6 层、2 个 KV 头。预填 4095 个 token，追加 1 个后触发。
    policy = Compression(3072, 512, 1024)
    pool = Qwen35PagedKVPool(
        num_layers=6,
        num_blocks=batch * 28,
        block_size=256,
        num_kv_heads=2,
        head_dim=256,
        max_model_len=4096,
        dtype=torch.bfloat16,
        device="cuda",
    )

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    updates = []
    for i in range(batch):
        handles = pool.append_many(
            [(i, [(rand(1, 2, 4095, 256), rand(1, 2, 4095, 256)) for _ in range(6)])]
        )[i]
        updates.append(
            (
                i,
                [
                    Qwen35KVDelta(
                        p, rand(1, 2, 1, 256), rand(1, 2, 1, 256), rand(8, 256)
                    )
                    for p in handles
                ],
            )
        )
    ids = set(range(batch))
    entries, free = pool._entries.copy(), pool._free.copy()

    def trial(backend):
        # 替换只写新页，旧页一直可读。每轮恢复相同页表、输入和分配顺序。
        pool._entries, pool._free = entries.copy(), free.copy()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        t = perf_counter()
        if backend == "reference":
            pool.append_many([(i, policy.select(row)) for i, row in updates], ids)
        else:
            pool.append_many(updates, ids, compact=policy)
        torch.cuda.synchronize()
        ms = (perf_counter() - t) * 1000
        if pool.num_used_blocks != batch * 12:
            raise AssertionError("压缩后占用页数错误")
        return dict(ms=ms, extra_bytes=torch.cuda.max_memory_allocated() - start)

    names = ["reference", "triton"]
    result = {name: [] for name in names}
    for _ in range(5):
        for name in names:
            trial(name)
    for i in range(repeat):
        for name in names if i % 2 == 0 else names[::-1]:
            result[name].append(trial(name))
    # 单独核对实际写入的新页；比较不计入延迟和显存。
    trial("reference")
    expected = pool.storage[:, :, 16 * batch :].clone()
    trial("triton")
    actual = pool.storage[:, :, 16 * batch :]
    result["equal"] = torch.equal(actual, expected)
    result["summary"] = {
        name: distribution([r["ms"] for r in result[name]]) for name in names
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.repeat < 1 or args.output.exists():
        p.error("重复数需为正，输出文件必须不存在")
    torch.manual_seed(42)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, seed=42)
    for batch in [1, 4, 8, 16]:
        report[batch] = run(batch, args.repeat)
        print(batch, report[batch]["equal"], report[batch]["summary"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
    if not all(report[n]["equal"] for n in (1, 4, 8, 16)):
        raise SystemExit("新页与参考路径不一致，请检查分数和 Top-K 边界")
