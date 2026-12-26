import unittest
from unittest.mock import patch
import torch
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.layers.qwen35_batch_attention import flash_batch_attention
from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKVPool
from nanovllm.sampling_params import SamplingParams
from test_qwen35_engine import tiny_config
from test_qwen35_multimodal import payload, manual_generate
from test_qwen35_flash_attention import expected_attention


class BatchingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Qwen35ForCausalLM(tiny_config()).eval()

    @torch.inference_mode()
    def test_unequal_lengths_share_one_forward_and_projections(self):
        engine = Qwen35Engine(self.model, greedy=True, use_paged_kv=True)
        try:
            seqs = [Sequence([1, 2, 3, 4]), Sequence([5, 6])]
            for seq in seqs:
                seq.num_scheduled_tokens = len(seq)
            expected = [self.model(torch.tensor([s.token_ids])) for s in seqs]
            with (
                patch.object(
                    self.model, "forward", wraps=self.model.forward
                ) as forward,
                patch.object(
                    self.model.model.layers[0].linear_attn.in_proj_qkv,
                    "forward",
                    wraps=self.model.model.layers[0].linear_attn.in_proj_qkv.forward,
                ) as projection,
                patch.object(
                    self.model.model.embed_tokens,
                    "forward",
                    wraps=self.model.model.embed_tokens.forward,
                ) as embedding,
            ):
                actual = engine.executor.execute(seqs, True)
                self.assertEqual(forward.call_count, 1)
                self.assertEqual(projection.call_count, 1)
                self.assertEqual(embedding.call_count, 1)
            for i, seq in enumerate(seqs):
                torch.testing.assert_close(
                    actual[i], expected[i].logits[0, -1], atol=3e-5, rtol=1e-4
                )
                state = engine.executor.states.get(seq.seq_id)
                torch.testing.assert_close(
                    state.layers[0].conv,
                    expected[i].state.layers[0].conv,
                    atol=2e-6,
                    rtol=1e-5,
                )
                torch.testing.assert_close(
                    state.layers[0].recurrent,
                    expected[i].state.layers[0].recurrent,
                    atol=2e-6,
                    rtol=1e-5,
                )
                self.assertEqual(state.num_tokens, len(seq))
        finally:
            engine.close()

    @torch.inference_mode()
    def test_mixed_history_and_new_request_preserve_separate_offsets(self):
        engine = Qwen35Engine(self.model, use_paged_kv=True, greedy=True)
        try:
            a, b = Sequence([1, 2, 3, 4, 5, 6]), Sequence([7, 8, 9])
            a.num_scheduled_tokens = 2
            engine.executor.execute([a], True)
            a.num_cached_tokens = 2
            a.num_scheduled_tokens = 3
            b.num_scheduled_tokens = 3
            actual = engine.executor.execute([a, b], True)
            for i, tokens in enumerate((a.token_ids[:5], b.token_ids)):
                expected = self.model(torch.tensor([tokens])).logits[0, -1]
                torch.testing.assert_close(actual[i], expected, atol=3e-5, rtol=1e-4)
            self.assertEqual(engine.executor.states.get(a.seq_id).num_tokens, 5)
        finally:
            engine.close()

    def test_continuous_arrival_and_removal_use_changing_batches(self):
        engine = Qwen35Engine(
            self.model, use_paged_kv=True, max_num_batched_tokens=8, greedy=True
        )
        try:
            a = engine.add_request([1, 2], SamplingParams(max_tokens=3))
            b = engine.add_request([3], SamplingParams(max_tokens=1))
            engine.step()
            self.assertEqual(engine.last_step["batch_size"], 2)
            self.assertTrue(engine.scheduler.requests.get(b) is None)
            c = engine.add_request([4, 5, 6], SamplingParams(max_tokens=2))
            engine.step()
            self.assertEqual(engine.last_step["seq_ids"], [c])
            engine.step()
            self.assertEqual(engine.last_step["seq_ids"], [a, c])
            while not engine.is_finished():
                engine.step()
            self.assertEqual(engine.cache_stats()["active_slots"], 0)
        finally:
            engine.close()

    def test_multimodal_and_text_share_batch(self):
        p = payload()
        expected = manual_generate(self.model, p, 3)
        engine = Qwen35Engine(
            self.model, use_paged_kv=True, max_num_batched_tokens=32, greedy=True
        )
        serial = Qwen35Engine(
            self.model, use_paged_kv=True, batching=False, greedy=True
        )
        try:
            results = engine.generate(
                [p, [7, 8]], SamplingParams(max_tokens=3, ignore_eos=True)
            )
            self.assertEqual(results[0]["token_ids"], expected)
            self.assertEqual(
                results[1]["token_ids"],
                serial.generate(
                    [[7, 8]], SamplingParams(max_tokens=3, ignore_eos=True)
                )[0]["token_ids"],
            )
        finally:
            engine.close()
            serial.close()

    def test_batch_failure_does_not_commit_partial_requests(self):
        engine = Qwen35Engine(self.model, use_paged_kv=True, greedy=True)
        try:
            a = engine.add_request([1, 2], SamplingParams(max_tokens=3))
            b = engine.add_request([3], SamplingParams(max_tokens=3))
            with patch.object(
                self.model.model.layers[-1].mlp,
                "forward",
                side_effect=RuntimeError("batch failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "batch failed"):
                    engine.step()
            self.assertEqual(engine.cache_stats()["active_slots"], 0)
            self.assertEqual(
                [s.num_cached_tokens for s in engine.scheduler.waiting], [0, 0]
            )
            while not engine.is_finished():
                engine.step()
        finally:
            engine.close()

    @torch.inference_mode()
    def test_flash_ragged_queries_with_empty_and_paged_history(self):
        if not torch.cuda.is_available():
            self.skipTest("需要CUDA")
        torch.manual_seed(1)
        dtype = torch.bfloat16
        pool = Qwen35PagedKVPool(
            num_layers=1,
            num_blocks=3,
            block_size=256,
            num_kv_heads=2,
            head_dim=16,
            max_model_len=512,
            dtype=dtype,
            device="cuda",
        )
        oldk = torch.randn(1, 260, 2, 16, device="cuda", dtype=dtype)
        oldv = torch.randn_like(oldk)
        handle = pool.append_many(
            [(1, ((oldk.transpose(1, 2), oldv.transpose(1, 2)),))]
        )[1][0]
        q = torch.randn(2, 3, 4, 16, device="cuda", dtype=dtype)
        k = torch.randn(2, 3, 2, 16, device="cuda", dtype=dtype)
        v = torch.randn_like(k)
        with patch.object(pool, "read", side_effect=AssertionError("禁止重建历史")):
            actual = flash_batch_attention(q, k, v, [handle, None], [3, 1], 0.25)
        expected = expected_attention(
            q[:1], torch.cat((oldk, k[:1]), 1), torch.cat((oldv, v[:1]), 1), 260
        )
        torch.testing.assert_close(actual[:1].float(), expected, atol=0.01, rtol=0.03)
        expected = expected_attention(q[1:, :1], k[1:, :1], v[1:, :1], 0)
        torch.testing.assert_close(
            actual[1:, :1].float(), expected, atol=0.02, rtol=0.03
        )
        self.assertTrue(actual.isfinite().all())
        pool.close()


if __name__ == "__main__":
    unittest.main()
