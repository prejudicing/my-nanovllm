import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.layers.qwen35_flash_attention import flash_paged_attention, merge_attention
from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKVPool, Qwen35KVDelta
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.sampling_params import SamplingParams
from test_qwen35_engine import tiny_config


def expected_attention(q, k, v, start):
    q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))
    groups = q.size(1) // k.size(1)
    scores = (q @ k.repeat_interleave(groups, 1).transpose(-1, -2)) * q.size(-1) ** -0.5
    mask = torch.arange(k.size(2), device=q.device)[None, :] > start + torch.arange(q.size(2), device=q.device)[:, None]
    scores.masked_fill_(mask, float('-inf'))
    return (scores.softmax(-1) @ v.repeat_interleave(groups, 1)).transpose(1, 2)


class FlashAttentionTests(unittest.TestCase):
    def test_lse_merge_matches_single_softmax_and_handles_large_scores(self):
        torch.manual_seed(0)
        q, k, v = torch.randn(1, 3, 2, 8), torch.randn(1, 7, 2, 8), torch.randn(1, 7, 2, 8)
        scores = torch.einsum('bthd,bshd->bhts', q, k)
        a, b = scores[..., :4], scores[..., 4:]
        va, vb = v[:, :4], v[:, 4:]
        oa = torch.einsum('bhts,bshd->bthd', a.softmax(-1), va)
        ob = torch.einsum('bhts,bshd->bthd', b.softmax(-1), vb)
        actual = merge_attention(oa, a.logsumexp(-1), ob, b.logsumexp(-1))
        expected = torch.einsum('bhts,bshd->bthd', scores.softmax(-1), v)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(merge_attention(oa, a.logsumexp(-1) + 10000,
                                                  ob, b.logsumexp(-1) - 10000), oa, rtol=0, atol=0)

    def test_cpu_and_invalid_backend_fail_explicitly(self):
        q = torch.randn(1, 1, 2, 16)
        with self.assertRaises(ValueError):
            flash_paged_attention(q, q, q, None, .25)
        model = Qwen35ForCausalLM(tiny_config())
        with self.assertRaises(ValueError):
            Qwen35Engine(model, use_paged_kv=True, attention_backend='flash')
        with self.assertRaises(ValueError):
            Qwen35Engine(model, attention_backend='unknown')

    def test_delta_append_matches_full_append_and_rejects_wrong_start(self):
        pool = Qwen35PagedKVPool(num_layers=1, num_blocks=3, block_size=4, num_kv_heads=1,
                                head_dim=8, max_model_len=12, dtype=torch.float32, device='cpu')
        a, b = torch.randn(1, 1, 3, 8), torch.randn(1, 1, 3, 8)
        first = pool.append_many([(1, (Qwen35KVDelta(None, a, b),))])[1][0]
        new_a, new_b = torch.randn(1, 1, 4, 8), torch.randn(1, 1, 4, 8)
        current = pool.append_many([(1, (Qwen35KVDelta(first, new_a, new_b),))])[1][0]
        for actual, expected in zip(current.read(), (torch.cat((a, new_a), 2), torch.cat((b, new_b), 2))):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, '起点'):
            pool.append_many([(1, (Qwen35KVDelta(first, new_a, new_b),))])
        self.assertEqual(pool.num_used_blocks, 2)
        pool.close()

    @torch.inference_mode()
    def test_cuda_gqa_noncontiguous_pages_and_chunk_causality(self):
        if not torch.cuda.is_available():
            self.skipTest('需要CUDA与FlashAttention')
        for dtype in (torch.float16, torch.bfloat16):
            torch.manual_seed(17)
            pool = Qwen35PagedKVPool(num_layers=1, num_blocks=4, block_size=256, num_kv_heads=2,
                                    head_dim=16, max_model_len=512, dtype=dtype, device='cuda')
            key = torch.randn(1, 260, 2, 16, dtype=dtype, device='cuda')
            value = torch.randn_like(key)
            pair = lambda a, b: ((a.transpose(1, 2), b.transpose(1, 2)),)
            pool.append_many([(1, pair(key[:, :254], value[:, :254])),
                              (2, pair(key[:, :1], value[:, :1]))])
            handle = pool.append_many([(1, pair(key, value))])[1][0]
            self.assertEqual(handle.block_table, (0, 2))
            for length in (1, 3, 19):
                q = torch.randn(1, length, 4, 16, dtype=dtype, device='cuda')
                k = torch.randn(1, length, 2, 16, dtype=dtype, device='cuda')
                v = torch.randn_like(k)
                before = pool.storage.clone()
                with patch.object(pool, 'read', side_effect=AssertionError('不得重建历史KV')):
                    actual = flash_paged_attention(q, k, v, handle, .25)
                expected = expected_attention(q, torch.cat((key, k), 1), torch.cat((value, v), 1), 260)
                torch.testing.assert_close(actual.float(), expected, atol=.005, rtol=.02)
                torch.testing.assert_close(pool.storage, before, rtol=0, atol=0, equal_nan=True)
                # 首轮没有历史，也必须保留当前段的因果遮罩。
                actual = flash_paged_attention(q, k, v, None, .25)
                expected = expected_attention(q, k, v, 0)
                torch.testing.assert_close(actual.float(), expected, atol=.02, rtol=.03)
            pool.close()


class FlashEngineTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest('需要CUDA与FlashAttention')
        torch.manual_seed(0)
        cfg = tiny_config()
        cfg.max_position_embeddings = 320
        self.model = Qwen35ForCausalLM(cfg, device='cuda', dtype=torch.bfloat16).eval()

    def engine(self, backend='flash', budget=2):
        return Qwen35Engine(self.model, max_requests=2, max_model_len=320, max_num_batched_tokens=budget,
                            use_paged_kv=True, attention_backend=backend, greedy=True)

    @torch.inference_mode()
    def test_chunked_prefill_decode_without_history_materialization(self):
        engines = [self.engine(mode) for mode in ('flash', 'reference')]
        try:
            ids = [e.add_request([1, 2, 3, 4, 5], SamplingParams(max_tokens=3)) for e in engines]
            for _ in range(5):
                outputs = []
                for engine in engines:
                    seqs, prefill = engine.scheduler.schedule()
                    pool = engine.executor.states.kv_pool
                    if engine.executor.attention_backend == 'flash':
                        with patch.object(pool, 'read', side_effect=AssertionError('不得重建历史KV')):
                            logits = engine.executor.execute(seqs, prefill)
                    else:
                        logits = engine.executor.execute(seqs, prefill)
                    engine.scheduler.postprocess(seqs, logits.argmax(-1).tolist(), prefill)
                    outputs.append(logits)
                # BF16不同计算顺序在接近0处不适合只检查相对误差。
                error = (outputs[0].float() - outputs[1].float()).abs()
                self.assertLessEqual(error.max().item(), .08)
                self.assertLessEqual(error.mean().item(), .03)
                self.assertEqual(outputs[0].argmax(-1).tolist(), outputs[1].argmax(-1).tolist())
            self.assertTrue(all(e.is_finished() for e in engines))
            self.assertTrue(all(e.cache_stats()['kv_used_blocks'] == 0 for e in engines))
        finally:
            for engine in engines:
                engine.close()

    def test_failure_sampling_and_commit_preserve_old_hybrid_state(self):
        engine = self.engine(budget=8)
        try:
            seq_id = engine.add_request([1, 2], SamplingParams(max_tokens=3))
            engine.step()
            manager = engine.executor.states
            old = manager.get(seq_id)
            snapshot = old.layers[1].read()
            # 前向和采样都不能提前写入KV池。
            engine.executor.greedy = False
            with patch('torch.multinomial', side_effect=RuntimeError('sampling failed')):
                with self.assertRaisesRegex(RuntimeError, 'sampling failed'):
                    engine.step()
            self.assertIs(manager.get(seq_id), old)
            for actual, expected in zip(old.layers[1].read(), snapshot):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            engine.executor.greedy = True
            with patch.object(manager.kv_pool, '_write_suffix', side_effect=RuntimeError('write failed')):
                with self.assertRaisesRegex(RuntimeError, 'write failed'):
                    engine.step()
            self.assertIs(manager.get(seq_id), old)
            self.assertEqual(engine.scheduler.requests[seq_id].num_cached_tokens, 2)
            while not engine.is_finished():
                engine.step()
        finally:
            engine.close()

    def test_cross_block_decode_preemption_cancel_and_reuse(self):
        engine = self.engine(budget=255)
        try:
            sp = SamplingParams(max_tokens=4)
            seq_id = engine.add_request([i % 100 for i in range(255)], sp)
            engine.step()
            engine.step()
            engine.step()
            self.assertEqual(len(engine.scheduler.requests[seq_id].block_table), 2)
            old = engine.executor.states.get(seq_id).layers[1]
            tokens = list(engine.scheduler.requests[seq_id].completion_token_ids)
            self.assertTrue(engine.preempt(seq_id))
            self.assertEqual(engine.cache_stats()['kv_used_blocks'], 0)
            with self.assertRaises(ValueError):
                old.read()
            while not engine.is_finished():
                engine.step()
            self.assertEqual(engine.result(seq_id)['token_ids'][:3], tokens)
            new_id = engine.add_request([4, 5], sp)
            engine.step()
            engine.cancel(new_id)
            self.assertEqual(engine.cache_stats()['kv_used_blocks'], 0)
            self.assertEqual(engine.cache_stats()['active_slots'], 0)
        finally:
            engine.close()

    @torch.inference_mode()
    def test_real_model_flash_logits_and_tokens(self):
        path = Path('models/Qwen3.5-0.8B-reference')
        if not list(path.glob('*.safetensors')):
            self.skipTest('需要本地真实检查点')
        cfg = SimpleNamespace(**json.loads((path / 'config.json').read_text())['text_config'])
        model = Qwen35ForCausalLM(cfg, device='cuda', dtype=torch.bfloat16).eval()
        model.load_weights(path)
        engines = [Qwen35Engine(model, max_requests=1, max_model_len=32, max_num_batched_tokens=2,
                                use_paged_kv=True, attention_backend=backend, greedy=True)
                   for backend in ('flash', 'reference')]
        max_error, mean_error = 0., 0.
        try:
            for engine in engines:
                engine.add_request([760, 6511, 314, 9338, 369], SamplingParams(max_tokens=3, ignore_eos=True))
            for _ in range(5):
                outputs = []
                tokens = []
                for engine in engines:
                    seqs, prefill = engine.scheduler.schedule()
                    pool = engine.executor.states.kv_pool
                    if engine.executor.attention_backend == 'flash':
                        with patch.object(pool, 'read', side_effect=AssertionError('不得重建历史KV')):
                            logits = engine.executor.execute(seqs, prefill)
                    else:
                        logits = engine.executor.execute(seqs, prefill)
                    sampled = logits.argmax(-1).tolist()
                    engine.scheduler.postprocess(seqs, sampled, prefill)
                    outputs.append(logits.float())
                    tokens.append(sampled)
                error = (outputs[0] - outputs[1]).abs()
                max_error, mean_error = max(max_error, error.max().item()), max(mean_error, error.mean().item())
                self.assertLessEqual(error.max().item(), .25)
                self.assertLessEqual(error.mean().item(), .035)
                self.assertEqual(tokens[0], tokens[1])
            self.assertTrue(all(e.is_finished() for e in engines))
            print(f'\n真实BF16 Flash/reference逐轮logits: max_abs={max_error:.6f}, max_mean_abs={mean_error:.6f}')
        finally:
            for engine in engines:
                engine.close()


if __name__ == '__main__':
    unittest.main()
