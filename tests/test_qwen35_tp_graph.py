"""同一份权重在 TP eager / Graph 下的分块、抢占、压缩和槽位复用。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.sampling_params import SamplingParams
from test_llm_dispatch import write_checkpoint


class TPGraphTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要两张 GPU")
    def test_nccl_graph_matches_eager(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            write_checkpoint(path)
            self.assertEqual(self.generate(path, False), self.generate(path, True))

    def generate(self, path, graph):
        engine = Qwen35Engine.from_pretrained(
            path,
            tensor_parallel_size=2,
            greedy=True,
            dtype=torch.float16,
            attention_backend="flash",
            max_requests=2,
            max_num_seqs=2,
            max_num_batched_tokens=6,
            use_paged_kv=True,
            cuda_graph=graph,
            compression=dict(keep=5, recent=2, interval=4, backend="triton"),
        )
        try:
            ids = []

            def add(tokens, count):
                ids.append(
                    engine.add_request(
                        tokens, SamplingParams(max_tokens=count, ignore_eos=True)
                    )
                )

            # 首条请求 Prefill 为 6+1；单 token Prefill 不能误走图。
            add([1, 2, 3, 4, 5, 6, 7], 9)
            add([2, 3, 4, 5, 6, 7], 6)
            decodes = 0
            retries = 0
            for _ in range(64):
                if graph and decodes == 1 and not retries:
                    # 首条请求已有 8 个物理位置，再推进一步触发压缩。
                    # rank 1 已提交临时页，rank 0 在图重放后写页失败。
                    old = engine.executor.states.get(ids[0])
                    self.assertEqual(old.kv_length, 8)
                    with patch(
                        "nanovllm.layers.qwen35_paged_compression.compact_batch",
                        side_effect=RuntimeError("abort"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "abort"):
                            engine.step()
                    self.assertIs(engine.executor.states.get(ids[0]), old)
                    self.assertEqual(engine.cache_stats()["compressions"], 0)
                    retries += 1
                engine.step()
                if engine.last_step["phase"] == "decode":
                    decodes += 1
                    if decodes == 2:
                        self.assertTrue(engine.preempt(ids[0]))
                if engine.is_finished():
                    if len(ids) == 3:
                        break
                    add([5, 6, 7, 8, 9, 10, 11], 5)
            self.assertTrue(engine.is_finished())
            self.assertGreater(decodes, 2)
            stats = engine.cache_stats()
            self.assertEqual((stats["kv_used_blocks"], stats["active_slots"]), (0, 0))
            self.assertGreater(stats["compressions"], 0)
            self.assertEqual(
                [x["graph_replays"] for x in engine.memory_stats()],
                [decodes + retries if graph else 0] * 2,
            )
            return [engine.result(i)["token_ids"] for i in ids]
        finally:
            engine.close()
