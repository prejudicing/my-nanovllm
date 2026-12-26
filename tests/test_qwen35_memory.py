import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from nanovllm import LLM, SamplingParams
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.qwen35_memory import cache_budget
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from test_qwen35_engine import tiny_config


class MemoryTests(unittest.TestCase):
    def test_budget_uses_tightest_rank_after_weights(self):
        self.assertEqual(cache_budget([(900, 1000), (500, 800)], 0.75), 300)
        for value in (True, 1, 0, -1, float("nan"), float("inf"), "0.9"):
            with self.assertRaises(ValueError):
                cache_budget([(900, 1000)], value)
        with self.assertRaisesRegex(ValueError, "超出目标"):
            cache_budget([(900, 1000), (100, 1000)], 0.8)

    def test_invalid_combinations(self):
        for opts in (
            dict(use_paged_kv=False),
            dict(use_paged_kv=True),
            dict(use_paged_kv=True, cache_budget_bytes=1024),
        ):
            with self.assertRaises(ValueError):
                Qwen35Engine(
                    Qwen35ForCausalLM(tiny_config()), gpu_memory_utilization=0.8, **opts
                )

    def test_capacity_matches_explicit_budget(self):
        model = Qwen35ForCausalLM(tiny_config())
        base = Qwen35Engine(model, max_requests=1, use_paged_kv=True)
        budget = 2 * base.cache_stats()["planned_cache_bytes"]
        base.close()
        with patch(
            "nanovllm.engine.qwen35_memory.plan_gpu_memory",
            return_value=(budget, [[budget, budget * 2]]),
        ):
            engine = Qwen35Engine(
                Qwen35ForCausalLM(tiny_config()),
                max_requests=4,
                use_paged_kv=True,
                gpu_memory_utilization=0.8,
            )
            self.addCleanup(engine.close)
            stats = engine.cache_stats()
            self.assertEqual(stats["capacity"], 2)
            self.assertEqual(
                stats["allocated_linear_pool_bytes"] + stats["allocated_kv_pool_bytes"],
                budget,
            )

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要两张 GPU")
    def test_tp_memory_and_multimodal_weights(self):
        path = Path("models/Qwen3.5-0.8B-reference")
        if not list(path.glob("*.safetensors")):
            self.skipTest("需要真实检查点")
        with LLM(
            path,
            tensor_parallel_size=2,
            max_num_seqs=1,
            max_model_len=64,
            gpu_memory_utilization=0.95,
            greedy=True,
        ) as llm:
            stats = llm.cache_stats()
            snapshots = stats["gpu_memory_at_plan"]
            self.assertEqual(len(snapshots), 2)
            self.assertEqual(stats["budget_bytes"], cache_budget(snapshots, 0.95))
            before = llm.memory_stats(reset_peak=True)
            self.assertEqual(len(before), 2)
            self.assertGreater(before[0]["weight_bytes"], before[1]["weight_bytes"])
            result = llm.generate(
                [[760, 6511, 314, 9338, 369]], SamplingParams(max_tokens=2)
            )
            self.assertEqual(result[0]["token_ids"], [11751, 13])
            for rank in llm.memory_stats():
                self.assertEqual(
                    rank["linear_pool_bytes"] + rank["kv_pool_bytes"],
                    stats["planned_cache_bytes"],
                )
                self.assertGreaterEqual(
                    rank["peak_allocated_bytes"], rank["allocated_bytes"]
                )
