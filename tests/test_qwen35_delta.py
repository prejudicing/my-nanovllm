import json
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F
from safetensors import safe_open

from nanovllm.layers.qwen35_conv import Qwen35CausalConv1d
from nanovllm.layers.qwen35_delta import gated_delta_rule, _l2_normalize
from nanovllm.layers.qwen35_norm import Qwen35RMSNorm

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule,
    )
except ImportError:
    torch_recurrent_gated_delta_rule = None


class DeltaTestCase(unittest.TestCase):
    def setUp(self):
        self.old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        self.old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(0)

    def tearDown(self):
        torch.backends.cudnn.allow_tf32 = self.old_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.old_matmul_tf32

    @staticmethod
    def inputs(device="cpu", dtype=torch.float32, length=7):
        q = torch.randn(2, length, 3, 8, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn(2, length, 3, 5, device=device, dtype=dtype)
        g = -torch.rand(2, length, 3, device=device, dtype=torch.float32)
        beta = torch.rand(2, length, 3, device=device, dtype=dtype)
        return q, k, v, g, beta


class DeltaSemanticsTests(DeltaTestCase):
    @torch.inference_mode()
    def test_hand_calculated_update(self):
        q = k = torch.ones(1, 2, 1, 1)
        v = torch.tensor([[[[2.]], [[4.]]]])
        output, state = gated_delta_rule(q, k, v, torch.zeros(1, 2, 1),
                                         torch.full((1, 2, 1), 0.5), normalize_qk=False)
        torch.testing.assert_close(output, torch.tensor([[[[1.]], [[2.5]]]]), atol=0, rtol=0)
        torch.testing.assert_close(state, torch.tensor([[[[2.5]]]]), atol=0, rtol=0)

    @torch.inference_mode()
    def test_zero_beta_and_decay(self):
        q = k = v = torch.ones(1, 1, 1, 1)
        initial = torch.tensor([[[[8.]]]])
        output, state = gated_delta_rule(q, k, v, torch.log(torch.tensor([[[0.5]]])),
                                         torch.zeros(1, 1, 1), initial, normalize_qk=False)
        torch.testing.assert_close(output, torch.tensor([[[[4.]]]]), atol=0, rtol=0)
        torch.testing.assert_close(state, torch.tensor([[[[4.]]]]), atol=0, rtol=0)
        self.assertEqual(initial.item(), 8.)

    @torch.inference_mode()
    def test_chunked_and_tokenwise_match_whole(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(device=device, dtype=dtype):
                    inputs = self.inputs(device, dtype)
                    initial = torch.randn(2, 3, 8, 5, device=device)
                    original = initial.clone()
                    whole, whole_state = gated_delta_rule(*inputs, initial)
                    for lengths in ([1] * 7, [2, 3, 2]):
                        offset, state, pieces = 0, initial, []
                        for length in lengths:
                            result, state = gated_delta_rule(
                                *(x[:, offset:offset + length] for x in inputs), state)
                            pieces.append(result)
                            offset += length
                        # CPU BF16的L2归一化在不同分段大小下存在舍入差异，官方也如此。
                        tolerance = 1e-2 if device == "cpu" and dtype == torch.bfloat16 else 0
                        torch.testing.assert_close(torch.cat(pieces, dim=1), whole, atol=tolerance, rtol=tolerance)
                        torch.testing.assert_close(state, whole_state, atol=tolerance, rtol=tolerance)
                    torch.testing.assert_close(initial, original, atol=0, rtol=0)
                    self.assertEqual(whole.dtype, dtype)
                    self.assertEqual(whole_state.dtype, torch.float32)
                    _, no_state = gated_delta_rule(*inputs, output_final_state=False)
                    self.assertIsNone(no_state)

    @torch.inference_mode()
    def test_fixed_normalized_inputs_have_exact_state_continuation(self):
        # 将归一化只做一次，隔离CPU BF16的归一化分段误差，单独验证递推续接。
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            inputs = list(self.inputs(device, torch.bfloat16))
            inputs[0], inputs[1] = _l2_normalize(inputs[0]), _l2_normalize(inputs[1])
            whole, final = gated_delta_rule(*inputs, normalize_qk=False)
            state, pieces = None, []
            for i in range(7):
                output, state = gated_delta_rule(*(x[:, i:i + 1] for x in inputs), state, normalize_qk=False)
                pieces.append(output)
            torch.testing.assert_close(torch.cat(pieces, dim=1), whole, atol=0, rtol=0)
            torch.testing.assert_close(state, final, atol=0, rtol=0)

    def test_invalid_shapes_and_state_dtype(self):
        q, k, v, g, beta = self.inputs()
        with self.assertRaises(ValueError):
            gated_delta_rule(q, k, v, g[:, :, :1], beta)
        with self.assertRaises(ValueError):
            gated_delta_rule(q, k, v, g, beta, torch.zeros(2, 3, 8, 5, dtype=torch.bfloat16))


@unittest.skipIf(torch_recurrent_gated_delta_rule is None, "官方对齐需要 .venv-qwen35-ref 环境")
class DeltaReferenceTests(DeltaTestCase):
    @torch.inference_mode()
    def test_matches_official_recurrent(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                for normalize in (False, True):
                    for has_state in (False, True):
                        with self.subTest(device=device, dtype=dtype, normalize=normalize, has_state=has_state):
                            inputs = self.inputs(device, dtype)
                            state = torch.randn(2, 3, 8, 5, device=device) if has_state else None
                            output, final = gated_delta_rule(*inputs, state, normalize_qk=normalize)
                            ref_output, ref_final = torch_recurrent_gated_delta_rule(
                                *inputs, initial_state=state, output_final_state=True,
                                use_qk_l2norm_in_kernel=normalize)
                            torch.testing.assert_close(output, ref_output, atol=0, rtol=0)
                            torch.testing.assert_close(final, ref_final, atol=0, rtol=0)

    @torch.inference_mode()
    def test_matches_chunk_algorithm_across_boundaries(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                for length in (1, 63, 64, 65):
                    with self.subTest(device=device, dtype=dtype, length=length):
                        inputs = self.inputs(device, dtype, length)
                        initial = torch.randn(2, 3, 8, 5, device=device)
                        output, state = gated_delta_rule(*inputs, initial)
                        expected, expected_state = torch_chunk_gated_delta_rule(
                            *inputs, initial_state=initial, output_final_state=True,
                            use_qk_l2norm_in_kernel=True)
                        tolerance = 2e-5 if dtype == torch.float32 else 2e-2
                        torch.testing.assert_close(output, expected, atol=tolerance, rtol=tolerance)
                        torch.testing.assert_close(state, expected_state, atol=2e-5, rtol=2e-5)

    @torch.inference_mode()
    def test_real_recurrent_states_match_prefill_baseline(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/Qwen3.5-0.8B-reference"
        files = sorted(checkpoint.glob("*.safetensors"))
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not files or not baseline.exists() or not torch.cuda.is_available():
            self.skipTest("需要真实权重、FP32基线和CUDA")
        cfg = json.loads((checkpoint / "config.json").read_text())["text_config"]
        heads, key_dim, value_dim = cfg["linear_num_key_heads"], cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
        value_heads = cfg["linear_num_value_heads"]
        checked = 0
        with safe_open(baseline, framework="pt", device="cpu") as states:
            for layer, kind in enumerate(cfg["layer_types"]):
                if kind != "linear_attention":
                    continue
                prefix = f"model.language_model.layers.{layer}."
                names = ["input_layernorm.weight", "linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight",
                         "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.A_log", "linear_attn.dt_bias"]
                weights = {}
                for file in files:
                    with safe_open(file, framework="pt", device="cpu") as f:
                        available = set(f.keys())
                        weights.update({name: f.get_tensor(prefix + name).float().cuda()
                                        for name in names if prefix + name in available})
                norm = Qwen35RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"]).cuda()
                norm.weight.copy_(weights["input_layernorm.weight"])
                hidden = norm(states.get_tensor(f"hidden_states.{layer}").cuda())
                mixed = F.linear(hidden, weights["linear_attn.in_proj_qkv.weight"])
                conv = Qwen35CausalConv1d(mixed.size(-1), cfg["linear_conv_kernel_dim"], device="cuda")
                conv.weight.copy_(weights["linear_attn.conv1d.weight"])
                mixed, _ = conv(mixed)
                q, k, v = mixed.split([heads * key_dim, heads * key_dim, value_heads * value_dim], dim=-1)
                q, k = (x.reshape(1, -1, heads, key_dim) for x in (q, k))
                v = v.reshape(1, -1, value_heads, value_dim)
                if value_heads != heads:
                    q, k = (x.repeat_interleave(value_heads // heads, dim=2) for x in (q, k))
                a = F.linear(hidden, weights["linear_attn.in_proj_a.weight"])
                beta = F.linear(hidden, weights["linear_attn.in_proj_b.weight"]).sigmoid()
                g = -weights["linear_attn.A_log"].exp() * F.softplus(a + weights["linear_attn.dt_bias"])
                _, state = gated_delta_rule(q, k, v, g, beta)
                expected = states.get_tensor(f"cache.prefill.recurrent_states.{layer}").cuda()
                with self.subTest(layer=layer):
                    torch.testing.assert_close(state, expected, atol=1e-5, rtol=1e-4)
                checked += 1
        self.assertEqual(checked, 18)


if __name__ == "__main__":
    unittest.main()
