import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.qwen35_cache import Qwen35CacheLayout, Qwen35CachePlan, Qwen35LinearStatePool
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.models.qwen35 import Qwen35ForCausalLM, Qwen35ModelState
from nanovllm.sampling_params import SamplingParams
from test_qwen35_engine import tiny_config


class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Qwen35ForCausalLM(tiny_config()).eval()
        self.layout = Qwen35CacheLayout.from_config(self.model.config, torch.float32)

    def test_budget_rounding_and_rejection(self):
        plan = Qwen35CachePlan.build(self.layout, 4, 257)
        self.assertEqual(plan.kv_reservation_bytes, 4 * 2 * self.layout.kv_block_bytes)
        per_request = plan.summary()['planned_cache_bytes'] // 4
        limited = Qwen35CachePlan.build(self.layout, 4, 257, per_request * 2)
        self.assertEqual(limited.capacity, 2)
        for budget in (0, per_request - 1, 1.5, True):
            with self.assertRaises(ValueError):
                Qwen35CachePlan.build(self.layout, 4, 257, budget)

    def test_checkpoint_layout_bytes(self):
        path = Path('models/Qwen3.5-0.8B-reference/config.json')
        if not path.exists():
            self.skipTest('本地配置不可用')
        raw = json.loads(path.read_text())
        layout = Qwen35CacheLayout.from_config(SimpleNamespace(**raw['text_config']), torch.bfloat16)
        self.assertEqual(layout.conv_bytes_per_request, 884736)
        self.assertEqual(layout.recurrent_bytes_per_request, 18 * 2**20)
        self.assertEqual(layout.kv_block_bytes, 3 * 2**20)
        plan = Qwen35CachePlan.build(layout, 8, 2048, 256 * 2**20)
        self.assertEqual(plan.capacity, 4)
        self.assertEqual(plan.summary()['planned_cache_bytes'], int(246.75 * 2**20))

    @torch.inference_mode()
    def test_pool_storage_reuse_and_close(self):
        plan = Qwen35CachePlan.build(self.layout, 1, 64)
        pool = Qwen35LinearStatePool(plan, 'cpu')
        self.assertEqual(pool.allocated_bytes, plan.linear_pool_bytes)
        ptr = pool.conv_pool.data_ptr()
        state = self.model(torch.tensor([[1, 2]])).state
        pool.reserve(1)
        pool.commit(1, state)
        stored = pool.get(1)
        self.assertEqual(stored.layers[0].conv.untyped_storage().data_ptr(), pool.conv_pool.untyped_storage().data_ptr())
        torch.testing.assert_close(stored.layers[0].recurrent, state.layers[0].recurrent)
        pool.release(1)
        pool.reserve(2)
        self.assertIsNone(pool.get(2))
        pool.commit(2, state)
        self.assertEqual(pool.conv_pool.data_ptr(), ptr)
        pool.clear()
        self.assertEqual(pool.allocated_bytes, plan.linear_pool_bytes)
        pool.close()
        self.assertEqual(pool.allocated_bytes, 0)
        with self.assertRaises(RuntimeError):
            pool.reserve(3)

    @torch.inference_mode()
    def test_atomic_copy_failure_and_retry(self):
        engine = Qwen35Engine(self.model, max_requests=2, max_num_batched_tokens=8, greedy=True)
        try:
            a = engine.add_request([1, 2], SamplingParams(max_tokens=3))
            engine.step()
            old = engine.executor.states.get(a)
            snapshot = old.layers[0].recurrent.clone()
            b = engine.add_request([3, 4], SamplingParams(max_tokens=3))
            pool = engine.executor.states
            with patch.object(pool, '_copy_to_bank', side_effect=RuntimeError('copy failed')):
                with self.assertRaisesRegex(RuntimeError, 'copy failed'):
                    engine.step()
            self.assertIs(pool.get(a), old)
            self.assertFalse(pool.contains(b))
            torch.testing.assert_close(old.layers[0].recurrent, snapshot)
            engine.step()
            # 直接模拟批量提交第二项失败，第一项也不能切换bank。
            before = [(i, pool.get(i)) for i in (a, b)]
            original = pool._copy_to_bank
            calls = []
            def fail_second(*args):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError('second copy')
                return original(*args)
            with patch.object(pool, '_copy_to_bank', side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, 'second copy'):
                    pool.commit_many(before)
            for i, state in before:
                self.assertIs(pool.get(i), state)
            with self.assertRaises(ValueError):
                pool.commit_many([(a, Qwen35ModelState((), 1))])
            while not engine.is_finished():
                engine.step()
        finally:
            engine.close()

    def test_pooled_and_unpooled_generation(self):
        engines = [Qwen35Engine(self.model, max_requests=2, max_num_batched_tokens=2,
                               greedy=True, use_state_pool=pooled) for pooled in (True, False)]
        try:
            results = [e.generate([[1, 2, 3], [4, 5]], SamplingParams(max_tokens=3)) for e in engines]
            self.assertEqual([r['token_ids'] for r in results[0]], [r['token_ids'] for r in results[1]])
            self.assertEqual(engines[0].cache_stats()['active_slots'], 0)
        finally:
            for engine in engines:
                engine.close()

    def test_budget_controls_engine_admission(self):
        per_request = Qwen35CachePlan.build(self.layout, 1, 64).summary()['planned_cache_bytes']
        engine = Qwen35Engine(self.model, max_requests=4, cache_budget_bytes=per_request, greedy=True)
        try:
            self.assertEqual(engine.executor.states.capacity, 1)
            results = engine.generate([[1, 2], [3, 4]], SamplingParams(max_tokens=2))
            self.assertEqual(len(results), 2)
        finally:
            engine.close()

    @torch.inference_mode()
    def test_bfloat16_pool_preserves_recurrent_precision(self):
        model = Qwen35ForCausalLM(tiny_config(), dtype=torch.bfloat16).eval()
        layout = Qwen35CacheLayout.from_config(model.config, torch.bfloat16)
        pool = Qwen35LinearStatePool(Qwen35CachePlan.build(layout, 1, 64), 'cpu')
        try:
            pool.reserve(0)
            pool.commit(0, model(torch.tensor([[1, 2]])).state)
            self.assertEqual(pool.get(0).layers[0].conv.dtype, torch.bfloat16)
            self.assertEqual(pool.get(0).layers[0].recurrent.dtype, torch.float32)
        finally:
            pool.close()


if __name__ == '__main__':
    unittest.main()
