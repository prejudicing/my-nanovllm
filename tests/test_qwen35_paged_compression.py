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

    def test_shared_observations_repeated_compression(self):
        """两请求同时压缩两轮，逐层比较 Triton 与独立的连续历史。"""
        torch.manual_seed(722)
        policy = Compression(
            17,
            5,
            8,
            pool_width=3,
            backend="triton",
            observation=4,
            sink=2,
            layer_selection="max",
        )
        pool = Qwen35PagedKVPool(
            num_layers=3,
            num_blocks=24,
            block_size=16,
            num_kv_heads=2,
            head_dim=16,
            max_model_len=128,
            dtype=torch.bfloat16,
            device="cuda",
        )
        handles, expected = {}, {}

        def data(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        for count in (25, 8):
            updates = []
            for seq in (0, 1):
                pairs = []
                for layer in range(3):
                    past = handles[seq][layer] if seq in handles else None
                    pairs.append(
                        Qwen35KVDelta(
                            past,
                            data(1, 2, count, 16),
                            data(1, 2, count, 16),
                            data(4, 8, 16).transpose(0, 1),
                        )
                    )
                keys = torch.cat([x.key for x in pairs])
                values = torch.cat([x.value for x in pairs])
                if seq in expected:
                    keys = torch.cat((expected[seq][0], keys), 2)
                    values = torch.cat((expected[seq][1], values), 2)
                selected = policy.rank(pairs, keys, values)
                expected[seq] = tuple(torch.cat(tensors) for tensors in zip(*selected))
                updates.append((seq, pairs))
            handles = pool.append_many(updates, {0, 1}, compact=policy)
            for seq, row in handles.items():
                for layer, handle in enumerate(row):
                    torch.testing.assert_close(
                        handle.read(),
                        tuple(t[layer : layer + 1] for t in expected[seq]),
                        rtol=0,
                        atol=0,
                    )
