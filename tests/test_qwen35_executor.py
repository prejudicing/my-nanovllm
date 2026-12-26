import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

from nanovllm.engine.qwen35_executor import Qwen35RequestExecutor, Qwen35RequestStateManager
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.models.qwen35 import Qwen35ForCausalLM


def tiny_config():
    return SimpleNamespace(
        hidden_size=32, intermediate_size=64, hidden_act="silu", rms_norm_eps=1e-6,
        num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=6, linear_conv_kernel_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.,
                         "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
        vocab_size=128, tie_word_embeddings=True, max_position_embeddings=64,
    )


def advance(seq, token=None):
    # 模拟调度器postprocess的进度更新；未完成分块不追加token。
    seq.num_cached_tokens += seq.num_scheduled_tokens
    seq.num_scheduled_tokens = 0
    if token is not None:
        seq.append_token(token)


class RequestExecutorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Qwen35ForCausalLM(tiny_config()).eval()
        self.executor = Qwen35RequestExecutor(self.model, max_requests=2, greedy=True)

    def tearDown(self):
        self.executor.close()

    def test_slot_capacity_release_and_reuse(self):
        manager = Qwen35RequestStateManager(1)
        self.assertEqual(manager.reserve(10), 0)
        self.assertEqual(manager.reserve(10), 0)
        with self.assertRaises(RuntimeError):
            manager.reserve(20)
        self.assertTrue(manager.release(10))
        self.assertFalse(manager.release(10))
        self.assertEqual(manager.reserve(20), 0)
        self.assertIsNone(manager.get(20))
        manager.clear()
        self.assertEqual(manager.num_active, 0)
        self.assertEqual(manager.num_free, 1)

    @torch.inference_mode()
    def test_interleaved_chunked_prefill_and_decode(self):
        a, b = Sequence([1, 2, 3, 4, 5]), Sequence([9, 8, 7])
        a.num_scheduled_tokens = 2
        first = self.executor.execute([a], True)
        expected = self.model(torch.tensor([[1, 2]])).logits[0, -1]
        torch.testing.assert_close(first[0], expected, atol=0, rtol=0)
        advance(a)
        a_state = self.executor.states.get(a.seq_id)
        b.num_scheduled_tokens = 3
        b_token = self.executor.run([b], True)[0]
        advance(b, b_token)
        self.assertIs(self.executor.states.get(a.seq_id), a_state)
        a.num_scheduled_tokens = 3
        a_token = self.executor.run([a], True)[0]
        advance(a, a_token)
        # 顺序改为[B,A]，状态必须跟随seq_id而非列表下标。
        for seq in (b, a):
            seq.num_scheduled_tokens = 1
        logits = self.executor.execute([b, a], False)
        for i, seq in enumerate((b, a)):
            expected = self.model(torch.tensor([seq.token_ids])).logits[0, -1]
            torch.testing.assert_close(logits[i], expected, atol=2e-5, rtol=2e-5)
            self.assertEqual(self.executor.states.get(seq.seq_id).num_tokens, seq.num_tokens)
        self.assertEqual(self.executor.states.num_active, 2)

    @torch.inference_mode()
    def test_preempt_recompute_and_completed_slot_reuse(self):
        seq = Sequence([1, 2, 3])
        seq.num_scheduled_tokens = 3
        token = self.executor.run([seq], True)[0]
        advance(seq, token)
        self.executor.release(seq.seq_id)
        # 抢占由外部调度器保留token历史并清零缓存进度。
        seq.num_cached_tokens = 0
        seq.num_scheduled_tokens = seq.num_tokens
        actual = self.executor.execute([seq], True)
        expected = self.model(torch.tensor([seq.token_ids])).logits[0, -1]
        torch.testing.assert_close(actual[0], expected, atol=0, rtol=0)
        seq.status = SequenceStatus.FINISHED
        self.executor.release(seq.seq_id)
        self.assertIsNone(self.executor.states.get(seq.seq_id))
        self.assertEqual(self.executor.states.num_active, 0)
        other = Sequence([11, 12])
        other.num_scheduled_tokens = 2
        actual = self.executor.execute([other], True)
        expected = self.model(torch.tensor([other.token_ids])).logits[0, -1]
        torch.testing.assert_close(actual[0], expected, atol=0, rtol=0)

    def test_unsafe_prefix_duplicate_and_capacity_rejected_before_compute(self):
        seq = Sequence([1, 2, 3])
        seq.num_scheduled_tokens = 2
        seq.num_cached_tokens = 1
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            with self.assertRaises(ValueError):
                self.executor.execute([seq], True)
            seq.num_cached_tokens = 0
            with self.assertRaises(ValueError):
                self.executor.execute([seq, seq], True)
            with self.assertRaises(ValueError):
                self.executor.execute([seq], False)
            full = Qwen35RequestExecutor(self.model, max_requests=1)
            other = Sequence([4, 5])
            other.num_scheduled_tokens = 2
            with self.assertRaises(RuntimeError):
                full.execute([seq, other], True)
            self.assertEqual(full.states.num_active, 0)
            forward.assert_not_called()

    @torch.inference_mode()
    def test_forward_failure_keeps_old_state_and_releases_new_slot(self):
        a, b = Sequence([1, 2, 3]), Sequence([4, 5])
        a.num_scheduled_tokens = 2
        self.executor.execute([a], True)
        advance(a)
        old = self.executor.states.get(a.seq_id)
        a.num_scheduled_tokens, b.num_scheduled_tokens = 1, 2
        original_forward = self.model.forward
        count = 0

        def fail_second(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("模拟第二条请求计算失败")
            return original_forward(*args, **kwargs)

        with patch.object(self.model, "forward", side_effect=fail_second):
            with self.assertRaises(RuntimeError):
                self.executor.execute([a, b], True)
        self.assertIs(self.executor.states.get(a.seq_id), old)
        self.assertFalse(self.executor.states.contains(b.seq_id))
        self.assertEqual(self.executor.states.num_free, 1)
        retried = self.executor.execute([a], True)
        expected = self.model(torch.tensor([a.token_ids])).logits[0, -1]
        torch.testing.assert_close(retried[0], expected, atol=2e-5, rtol=2e-5)

    @torch.inference_mode()
    def test_sampling_failure_does_not_advance_state(self):
        self.executor.greedy = False
        seq = Sequence([1, 2, 3])
        seq.num_scheduled_tokens = 3
        with patch("torch.multinomial", side_effect=RuntimeError("模拟采样失败")):
            with self.assertRaises(RuntimeError):
                self.executor.run([seq], True)
        self.assertEqual(self.executor.states.num_active, 0)
        self.assertEqual(seq.num_cached_tokens, 0)

    @torch.inference_mode()
    def test_sampling_respects_temperature_and_leaves_sequence_to_scheduler(self):
        self.executor.greedy = False
        seq = Sequence([1, 2, 3])
        seq.temperature = 0.5
        seq.num_scheduled_tokens = 3
        expected = torch.softmax(self.model(torch.tensor([seq.token_ids])).logits[:, -1].float() / 0.5, dim=-1)
        with patch("torch.multinomial", wraps=torch.multinomial) as sampling:
            token_ids = self.executor.run([seq], True)
            torch.testing.assert_close(sampling.call_args.args[0], expected, atol=0, rtol=0)
        self.assertEqual(len(token_ids), 1)
        self.assertTrue(0 <= token_ids[0] < 128)
        self.assertEqual(self.executor.states.get(seq.seq_id).num_tokens, 3)
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.token_ids, [1, 2, 3])

    @torch.inference_mode()
    def test_real_model_requests_interleave_without_cross_state(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "models/Qwen3.5-0.8B-reference"
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not baseline.exists() or not list(path.glob("*.safetensors")) or not torch.cuda.is_available():
            self.skipTest("需要真实权重、FP32基线和CUDA")
        old_flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            cfg = SimpleNamespace(**json.loads((path / "config.json").read_text())["text_config"])
            model = Qwen35ForCausalLM(cfg, device="cuda", dtype=torch.float32).eval()
            model.load_weights(path)
            executor = Qwen35RequestExecutor(model, 2, greedy=True)
            with safe_open(baseline, framework="pt") as saved:
                ids = saved.get_tensor("input_ids")[0].tolist()
                a, b = Sequence(ids), Sequence(list(reversed(ids[:3])))
                for seq in (a, b):
                    seq.num_scheduled_tokens = len(seq)
                    token = executor.run([seq], True)[0]
                    advance(seq, token)
                a.num_scheduled_tokens = b.num_scheduled_tokens = 1
                actual = executor.execute([b, a], False)
                for i, seq in enumerate((b, a)):
                    expected = model(torch.tensor([seq.token_ids], device="cuda")).logits[0, -1]
                    torch.testing.assert_close(actual[i], expected, atol=3e-5, rtol=1e-4)
            executor.close()
            self.assertEqual(executor.states.num_active, 0)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_flags


if __name__ == "__main__":
    unittest.main()
