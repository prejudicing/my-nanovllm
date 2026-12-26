import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKV, Qwen35PagedKVPool
from nanovllm.sampling_params import SamplingParams
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from test_qwen35_engine import tiny_config


def make_pool(num_blocks=8, dtype=torch.float32, device='cpu'):
    # 单元测试用4个token的小块，便于构造跨块；引擎仍按256规划。
    return Qwen35PagedKVPool(num_layers=2, num_blocks=num_blocks, block_size=4,
                            num_kv_heads=2, head_dim=3, max_model_len=32,
                            dtype=dtype, device=device)


def kv(length, offset=0, dtype=torch.float32, device='cpu'):
    base = torch.arange(2 * length * 3, dtype=dtype, device=device).reshape(1, 2, length, 3) + offset
    return tuple((base + layer * 1000, base + 500 + layer * 1000) for layer in range(2))


def extend(layers, length):
    extra = kv(length, offset=9000, dtype=layers[0][0].dtype, device=layers[0][0].device)
    return tuple(tuple(torch.cat((a, b), dim=2) for a, b in zip(old, new))
                 for old, new in zip(layers, extra))


class PagedKVTests(unittest.TestCase):
    def test_noncontiguous_blocks_partial_append_and_independent_layers(self):
        pool = make_pool()
        a, b = kv(3), kv(4, 123)
        first = pool.append_many([(1, a), (2, b)])
        old_a = first[1][0]
        a = extend(a, 6)
        current = pool.append_many([(1, a)])[1]
        self.assertEqual(pool.block_table(1), (0, 2, 3))
        self.assertEqual(pool.block_table(2), (1,))
        self.assertEqual(pool.num_used_blocks, 4)
        for handle, pair in zip(current, a):
            for actual, expected in zip(handle.read(), pair):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(first[2][1].read(), b[1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # 旧句柄仍可读取它对应的已提交前缀；读取结果独立于物理池。
        snapshot = old_a.read()
        torch.testing.assert_close(snapshot[0], a[0][0][:, :, :3], rtol=0, atol=0)
        snapshot[0].zero_()
        self.assertNotEqual(old_a.read()[0].sum().item(), 0)
        self.assertEqual(pool.allocated_bytes, pool.storage.numel() * 4)
        pool.close()

    def test_batch_failure_preserves_prefix_and_returns_new_blocks(self):
        pool = make_pool()
        a, b = kv(3), kv(3, 123)
        old = pool.append_many([(1, a), (2, b)])
        before_free = pool.num_free_blocks
        tables = pool.block_table(1), pool.block_table(2)
        original = pool._write_suffix
        calls = []
        def fail_second(*args):
            original(*args)
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError('write failure')
        updates = [(1, extend(a, 3)), (2, extend(b, 3))]
        with patch.object(pool, '_write_suffix', side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, 'write failure'):
                pool.append_many(updates)
        self.assertEqual(pool.num_free_blocks, before_free)
        self.assertEqual((pool.block_table(1), pool.block_table(2)), tables)
        for seq_id, expected in ((1, a), (2, b)):
            for handle, pair in zip(old[seq_id], expected):
                for actual, tensor in zip(handle.read(), pair):
                    torch.testing.assert_close(actual, tensor, rtol=0, atol=0)
        retry = pool.append_many(updates)
        for handle, pair in zip(retry[1], updates[0][1]):
            torch.testing.assert_close(handle.read()[0], pair[0], rtol=0, atol=0)
        pool.close()

    def test_capacity_validation_and_stale_handles(self):
        pool = make_pool(num_blocks=1)
        old = pool.append_many([(7, kv(4))])[7][0]
        with self.assertRaisesRegex(RuntimeError, '物理块不足'):
            pool.append_many([(7, extend(kv(4), 1))])
        with self.assertRaises(ValueError):
            pool.append_many([(7, kv(3))])
        with self.assertRaises(ValueError):
            pool.append_many([(7, kv(4, dtype=torch.bfloat16))])
        self.assertTrue(pool.release(7))
        self.assertFalse(pool.release(7))
        pool.append_many([(7, kv(2, 500))])
        with self.assertRaisesRegex(ValueError, '失效'):
            old.read()
        pool.clear()
        self.assertEqual(pool.num_free_blocks, 1)
        self.assertGreater(pool.allocated_bytes, 0)
        pool.close()
        self.assertEqual(pool.allocated_bytes, 0)
        with self.assertRaises(RuntimeError):
            pool.append_many([(1, kv(1))])

    def test_bfloat16_cuda_storage(self):
        if not torch.cuda.is_available():
            self.skipTest('需要CUDA')
        pool = make_pool(dtype=torch.bfloat16, device='cuda')
        data = kv(7, dtype=torch.bfloat16, device='cuda')
        handles = pool.append_many([(1, data)])[1]
        for handle, pair in zip(handles, data):
            for actual, expected in zip(handle.read(), pair):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        pool.close()


class PagedEngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        cfg = tiny_config()
        cfg.max_position_embeddings = 320
        self.model = Qwen35ForCausalLM(cfg).eval()

    def engine(self, paged=True, **kwargs):
        return Qwen35Engine(self.model, max_requests=2, max_model_len=320,
                            max_num_batched_tokens=255, greedy=True, use_paged_kv=paged, **kwargs)

    def test_chunked_prefill_decode_crosses_block_and_matches_dynamic(self):
        paged, dynamic = self.engine(), self.engine(False)
        try:
            prompt = [i % 100 for i in range(255)]
            sp = SamplingParams(max_tokens=4, ignore_eos=True)
            a, b = paged.add_request(prompt, sp), dynamic.add_request(prompt, sp)
            for expected_length, expected_blocks in ((255, 1), (256, 1), (257, 2)):
                paged.step()
                dynamic.step()
                ps, ds = paged.executor.states.get(a), dynamic.executor.states.get(b)
                self.assertEqual(ps.num_tokens, expected_length)
                handle = ps.layers[1]
                self.assertIsInstance(handle, Qwen35PagedKV)
                self.assertEqual(len(handle.block_table), expected_blocks)
                self.assertEqual(paged.scheduler.requests[a].block_table, list(handle.block_table))
                for actual, expected in zip(handle.read(), ds.layers[1]):
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
            paged.step()
            dynamic.step()
            self.assertEqual(paged.result(a)['token_ids'], dynamic.result(b)['token_ids'])
            stats = paged.cache_stats()
            self.assertEqual(stats['kv_used_blocks'], 0)
            self.assertEqual(stats['allocated_kv_pool_bytes'], stats['kv_reservation_bytes'])
        finally:
            paged.close()
            dynamic.close()
        self.assertEqual(paged.cache_stats()['allocated_kv_pool_bytes'], 0)

    def test_chunked_prefill_preemption_cancel_and_slot_reuse(self):
        engine = self.engine()
        reference = self.engine(False)
        try:
            sp = SamplingParams(max_tokens=3, ignore_eos=True)
            prompt = [i % 100 for i in range(280)]
            expected = reference.generate([prompt], sp)[0]['token_ids']
            a = engine.add_request(prompt, sp)
            engine.step()  # 首段255，仍在waiting。
            old_handle = engine.executor.states.get(a).layers[1]
            self.assertEqual(old_handle.num_tokens, 255)
            self.assertTrue(engine.preempt(a))
            self.assertEqual(engine.cache_stats()['kv_used_blocks'], 0)
            with self.assertRaises(ValueError):
                old_handle.read()
            while not engine.is_finished():
                engine.step()
            self.assertEqual(engine.result(a)['token_ids'], expected)
            b = engine.add_request([4, 5], sp)
            engine.step()
            self.assertGreater(engine.cache_stats()['kv_used_blocks'], 0)
            engine.cancel(b)
            self.assertEqual(engine.cache_stats()['kv_used_blocks'], 0)
            self.assertEqual(engine.generate([[2, 3]], sp)[0]['token_ids'],
                             reference.generate([[2, 3]], sp)[0]['token_ids'])
        finally:
            engine.close()
            reference.close()

    def test_kv_copy_failure_rolls_back_entire_hybrid_step(self):
        engine = self.engine()
        try:
            sp = SamplingParams(max_tokens=3, ignore_eos=True)
            ids = [engine.add_request(prompt, sp) for prompt in ([1, 2], [3, 4])]
            engine.step()
            manager = engine.executor.states
            old = [manager.get(i) for i in ids]
            snapshots = [s.layers[1].read() for s in old]
            used = manager.kv_pool.num_used_blocks
            original = manager.kv_pool._write_suffix
            calls = []
            def fail_second(*args):
                original(*args)
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError('KV copy failed')
            with patch.object(manager.kv_pool, '_write_suffix', side_effect=fail_second):
                with self.assertRaisesRegex(RuntimeError, 'KV copy failed'):
                    engine.step()
            for seq_id, state, pair in zip(ids, old, snapshots):
                self.assertIs(manager.get(seq_id), state)
                self.assertEqual(engine.scheduler.requests[seq_id].num_cached_tokens, 2)
                self.assertEqual(engine.scheduler.requests[seq_id].num_scheduled_tokens, 0)
                for actual, expected in zip(state.layers[1].read(), pair):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(manager.kv_pool.num_used_blocks, used)
            while not engine.is_finished():
                engine.step()
            # 新请求在提交失败后也必须释放新预留的slot和物理块。
            new_id = engine.add_request([5, 6], sp)
            with patch.object(manager.kv_pool, '_write_suffix', side_effect=RuntimeError('new failed')):
                with self.assertRaises(RuntimeError):
                    engine.step()
            self.assertFalse(manager.contains(new_id))
            self.assertEqual(manager.kv_pool.num_used_blocks, 0)
            engine.step()
        finally:
            engine.close()

    @torch.inference_mode()
    def test_real_model_paged_logits_match_dynamic_fp32(self):
        path = Path('models/Qwen3.5-0.8B-reference')
        if not torch.cuda.is_available() or not list(path.glob('*.safetensors')):
            self.skipTest('需要真实检查点及CUDA')
        old_flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        engines = []
        try:
            cfg = SimpleNamespace(**json.loads((path / 'config.json').read_text())['text_config'])
            model = Qwen35ForCausalLM(cfg, device='cuda', dtype=torch.float32).eval()
            model.load_weights(path)
            engines = [Qwen35Engine(model, max_requests=1, max_model_len=32,
                                    max_num_batched_tokens=2, greedy=True, use_paged_kv=mode)
                       for mode in (True, False)]
            for engine in engines:
                engine.add_request([760, 6511, 314, 9338, 369], SamplingParams(max_tokens=3))
            # 分块续接和decode每一轮比较全部词表logits。
            for _ in range(5):
                logits = []
                for engine in engines:
                    seqs, prefill = engine.scheduler.schedule()
                    value = engine.executor.execute(seqs, prefill)
                    logits.append(value)
                    engine.scheduler.postprocess(seqs, value.argmax(-1).tolist(), prefill)
                torch.testing.assert_close(logits[0], logits[1], atol=3e-5, rtol=1e-4)
            self.assertTrue(all(e.is_finished() for e in engines))
            self.assertEqual(engines[0].cache_stats()['kv_used_blocks'], 0)
        finally:
            for engine in engines:
                engine.close()
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_flags


if __name__ == '__main__':
    unittest.main()
