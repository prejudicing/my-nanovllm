import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.sequence import SequenceStatus
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.sampling_params import SamplingParams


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


@torch.inference_mode()
def independent_greedy(model, prompt, count):
    result = model(torch.tensor([prompt], device=model.model.embed_tokens.weight.device))
    tokens = []
    for i in range(count):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        if i + 1 != count:
            result = model(token, state=result.state)
    return tokens


class Qwen35EngineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = Qwen35ForCausalLM(tiny_config()).eval()
        self.engine = Qwen35Engine(self.model, max_requests=2, max_num_seqs=2,
                                  max_num_batched_tokens=2, greedy=True)

    def tearDown(self):
        self.engine.close()

    def drain(self, engine=None):
        engine = engine or self.engine
        trace = []
        for _ in range(100):
            if engine.is_finished():
                return trace
            engine.step()
            trace.append(dict(engine.last_step))
        self.fail("调度没有在限定轮数内取得进展")

    @torch.inference_mode()
    def test_dynamic_arrival_chunked_prefill_decode_and_finish(self):
        a = self.engine.add_request([1, 2, 3, 4, 5], SamplingParams(max_tokens=3))
        outputs, count = self.engine.step()
        self.assertEqual(outputs, [])
        self.assertEqual(count, 2)
        seq = self.engine.scheduler.requests[a]
        self.assertEqual(seq.num_cached_tokens, 2)
        self.assertEqual(seq.num_completion_tokens, 0)
        b = self.engine.add_request([9, 8, 7], SamplingParams(max_tokens=2))
        trace = self.drain()
        self.assertTrue(any(t["phase"] == "decode" and len(t["seq_ids"]) == 2 for t in trace))
        self.assertEqual(self.engine.result(a)["token_ids"], independent_greedy(self.model, [1, 2, 3, 4, 5], 3))
        self.assertEqual(self.engine.result(b)["token_ids"], independent_greedy(self.model, [9, 8, 7], 2))
        self.assertEqual(self.engine.result(a)["finish_reason"], "max_tokens")
        self.assertEqual(self.engine.executor.states.num_active, 0)

    @torch.inference_mode()
    def test_one_slot_waits_for_running_request_instead_of_deadlocking(self):
        engine = Qwen35Engine(self.model, max_requests=1, max_num_seqs=2,
                             max_num_batched_tokens=16, greedy=True)
        a = engine.add_request([1, 2, 3], SamplingParams(max_tokens=3))
        b = engine.add_request([7, 8], SamplingParams(max_tokens=2))
        engine.step()
        engine.step()
        self.assertEqual(engine.last_step["phase"], "decode")
        self.assertEqual(engine.last_step["seq_ids"], [a])
        self.assertIn(b, engine.last_step["waiting"])
        self.drain(engine)
        self.assertEqual(engine.executor.states.num_active, 0)
        self.assertEqual(engine.result(b)["token_ids"], independent_greedy(self.model, [7, 8], 2))
        engine.close()

    @torch.inference_mode()
    def test_preempt_recomputes_history_and_preserves_generation(self):
        prompt = [1, 2, 3, 4, 5]
        seq_id = self.engine.add_request(prompt, SamplingParams(max_tokens=3))
        while self.engine.scheduler.requests[seq_id].status != SequenceStatus.RUNNING:
            self.engine.step()
        seq = self.engine.scheduler.requests[seq_id]
        history = list(seq.token_ids)
        self.assertTrue(self.engine.preempt(seq_id))
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.token_ids, history)
        self.assertIsNone(self.engine.executor.states.get(seq_id))
        self.drain()
        self.assertEqual(self.engine.result(seq_id)["token_ids"], independent_greedy(self.model, prompt, 3))

    def test_cancel_waiting_partial_and_running_requests(self):
        waiting = self.engine.add_request([1, 2, 3], SamplingParams(max_tokens=3))
        self.assertEqual(self.engine.cancel(waiting).finish_reason, "cancelled")
        partial = self.engine.add_request([4, 5, 6], SamplingParams(max_tokens=3))
        self.engine.step()
        self.assertEqual(self.engine.executor.states.num_active, 1)
        self.engine.cancel(partial)
        running = self.engine.add_request([7], SamplingParams(max_tokens=3))
        self.engine.step()
        self.assertEqual(self.engine.scheduler.requests[running].status, SequenceStatus.RUNNING)
        self.engine.cancel(running)
        self.assertTrue(self.engine.is_finished())
        self.assertEqual(self.engine.executor.states.num_active, 0)
        self.assertIsNone(self.engine.cancel(running))

    @torch.inference_mode()
    def test_eos_and_ignore_eos_release_state(self):
        prompt = [1, 2, 3]
        eos = independent_greedy(self.model, prompt, 1)[0]
        engine = Qwen35Engine(self.model, greedy=True, eos_token_id=eos, max_num_batched_tokens=2)
        first = engine.generate([prompt], SamplingParams(max_tokens=4))[0]
        self.assertEqual(first["token_ids"], [eos])
        self.assertEqual(first["finish_reason"], "eos")
        second = engine.generate([prompt], SamplingParams(max_tokens=2, ignore_eos=True))[0]
        self.assertEqual(len(second["token_ids"]), 2)
        self.assertEqual(second["finish_reason"], "max_tokens")
        self.assertEqual(engine.executor.states.num_active, 0)
        engine.close()

    def test_failed_step_can_retry_without_queue_or_state_corruption(self):
        seq_id = self.engine.add_request([1, 2, 3], SamplingParams(max_tokens=2))
        with patch.object(self.model, "forward", side_effect=RuntimeError("模拟前向失败")):
            with self.assertRaises(RuntimeError):
                self.engine.step()
        seq = self.engine.scheduler.requests[seq_id]
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.num_scheduled_tokens, 0)
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(self.engine.executor.states.num_active, 0)
        self.drain()
        self.assertEqual(len(self.engine.result(seq_id)["token_ids"]), 2)

    def test_validation_close_and_synchronous_generate(self):
        with self.assertRaises(ValueError):
            self.engine.add_request([1] * 63, SamplingParams(max_tokens=2))
        with self.assertRaises(ValueError):
            self.engine.generate([[1], [2]], [SamplingParams(max_tokens=1)])
        with self.assertRaises(ValueError):
            self.engine.generate([[1], [129]], SamplingParams(max_tokens=1))
        self.assertTrue(self.engine.is_finished())
        outputs = self.engine.generate([[1, 2], [7]], SamplingParams(max_tokens=2))
        self.assertEqual([len(out["token_ids"]) for out in outputs], [2, 2])
        seq_id = self.engine.add_request([1, 2, 3], SamplingParams(max_tokens=2))
        self.engine.step()
        self.engine.close()
        self.engine.close()
        self.assertEqual(self.engine.result(seq_id)["finish_reason"], "cancelled")
        self.assertEqual(self.engine.executor.states.num_active, 0)
        with self.assertRaises(RuntimeError):
            self.engine.step()

    @torch.inference_mode()
    def test_real_model_scheduled_generation_matches_baseline(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "models/Qwen3.5-0.8B-reference"
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not baseline.exists() or not list(path.glob("*.safetensors")) or not torch.cuda.is_available():
            self.skipTest("需要真实检查点、FP32基线和CUDA")
        old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            cfg = SimpleNamespace(**json.loads((path / "config.json").read_text())["text_config"])
            model = Qwen35ForCausalLM(cfg, device="cuda", dtype=torch.float32).eval()
            model.load_weights(path)
            engine = Qwen35Engine(model, max_requests=1, max_num_seqs=2, max_num_batched_tokens=2, greedy=True)
            with safe_open(baseline, framework="pt") as saved:
                prompt = saved.get_tensor("input_ids")[0].tolist()
                outputs = engine.generate([prompt, prompt[:3]], SamplingParams(max_tokens=3, ignore_eos=True))
                expected = saved.get_tensor("generated_ids")[0, len(prompt):len(prompt) + 3].tolist()
                self.assertEqual(outputs[0]["token_ids"], expected)
                self.assertEqual(outputs[1]["token_ids"], independent_greedy(model, prompt[:3], 3))
            self.assertEqual(engine.executor.states.num_active, 0)
            engine.close()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


if __name__ == "__main__":
    unittest.main()
