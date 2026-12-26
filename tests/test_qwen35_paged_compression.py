import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.qwen35_compression import Compression
from nanovllm.layers.qwen35_paged_kv import Qwen35KVDelta, Qwen35PagedKVPool


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class PagedCompressionTests(unittest.TestCase):
    def test_batched_gqa_replacement_and_rollback(self):
        torch.manual_seed(192)
        for dim in (16, 256):
            pool = Qwen35PagedKVPool(
                num_layers=2,
                num_blocks=40,
                block_size=16,
                num_kv_heads=2,
                head_dim=dim,
                max_model_len=256,
                dtype=torch.bfloat16,
                device="cuda",
            )
            policy = Compression(33, 9, 32, backend="triton")

            def data(n):
                return torch.randn(
                    1, n, 2, dim, device="cuda", dtype=torch.bfloat16
                ).transpose(1, 2)

            # 交替申请页，覆盖非连续块、跨页、无历史和单步 Decode。
            history = [0, 48, 48, 64, 13]
            for n in (8, 256):
                updates = [
                    (i, [(data(min(t, n)), data(min(t, n))) for _ in range(2)])
                    for i, t in enumerate(history)
                    if t
                ]
                handles = pool.append_many(updates)
            updates, expected = [], {}
            for i, t in enumerate(history):
                pairs = [
                    Qwen35KVDelta(
                        handles[i][j] if t else None,
                        data(65 - t),
                        data(65 - t),
                        torch.randn(8, dim, device="cuda", dtype=torch.bfloat16),
                    )
                    for j in range(2)
                ]
                expected[i] = policy.select(pairs)
                updates.append((i, pairs))
            old = list(pool._free)
            from nanovllm.layers.qwen35_paged_compression import _run

            written = []

            def fail_second(*args):
                if written:
                    raise RuntimeError("abort")
                _run(*args)
                written.append(True)

            with patch(
                "nanovllm.layers.qwen35_paged_compression._run", side_effect=fail_second
            ):
                with self.assertRaisesRegex(RuntimeError, "abort"):
                    pool.append_many(updates, set(expected), compact=policy)
            self.assertTrue(written)
            self.assertEqual(list(pool._free), old)
            for i, row in handles.items():
                self.assertEqual(pool.block_table(i), row[0].block_table)
            new = pool.append_many(updates, set(expected), compact=policy)
            for i, row in new.items():
                for handle, target in zip(row, expected[i]):
                    torch.testing.assert_close(handle.read(), target, atol=0, rtol=0)
                pool.release(i)
            self.assertEqual(pool.num_used_blocks, 0)
