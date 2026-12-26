import json
from pathlib import Path
import unittest

import torch
from safetensors import safe_open

from nanovllm.layers.qwen35_conv import Qwen35CausalConv1d
from nanovllm.layers.qwen35_norm import Qwen35RMSNorm

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_causal_conv1d_update
except ImportError:
    torch_causal_conv1d_update = None


class ConvTestCase(unittest.TestCase):
    def setUp(self):
        self.previous_tf32 = torch.backends.cudnn.allow_tf32
        self.previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        torch.backends.cudnn.allow_tf32 = self.previous_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.previous_matmul_tf32


class CausalConvTests(ConvTestCase):
    @torch.inference_mode()
    def test_explicit_window_and_state(self):
        # 单通道，权重[1,10,100]，便于人工确认当前token位于卷积窗口右端。
        conv = Qwen35CausalConv1d(1, 3)
        conv.weight.copy_(torch.tensor([[[1., 10., 100.]]]))
        x = torch.tensor([[[1.], [2.], [3.], [4.]]])
        output, state = conv(x)
        expected = torch.nn.functional.silu(torch.tensor([[[100.], [210.], [321.], [432.]]]))
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        torch.testing.assert_close(state, torch.tensor([[[2., 3., 4.]]]), atol=0, rtol=0)
        # 状态存的是输入而非卷积输出，且新状态不持有整段输入。
        x.zero_()
        torch.testing.assert_close(state, torch.tensor([[[2., 3., 4.]]]), atol=0, rtol=0)

    @torch.inference_mode()
    def test_short_prefill_zero_padding_and_causality(self):
        torch.manual_seed(0)
        conv = Qwen35CausalConv1d(2, 4)
        x = torch.randn(1, 7, 2)
        _, short_state = conv(x[:, :2])
        expected_state = torch.cat((torch.zeros(1, 2, 2), x[:, :2].transpose(1, 2)), dim=-1)
        torch.testing.assert_close(short_state, expected_state, atol=0, rtol=0)
        before, _ = conv(x)
        changed = x.clone()
        changed[:, 4:] += 10
        after, _ = conv(changed)
        torch.testing.assert_close(before[:, :4], after[:, :4], atol=0, rtol=0)

    @torch.inference_mode()
    def test_chunked_and_tokenwise_state_isolation(self):
        torch.manual_seed(0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for dtype in (torch.float32, torch.bfloat16):
                for width in (1, 4):
                    with self.subTest(device=device, dtype=dtype, width=width):
                        conv = Qwen35CausalConv1d(12, width, device=device, dtype=dtype)
                        x = torch.randn(2, 9, 12, device=device, dtype=dtype)
                        whole, whole_state = conv(x)
                        for lengths in ([1] * 9, [2, 3, 4], [5, 4]):
                            state, offset, parts = None, 0, []
                            for length in lengths:
                                old_state = None if state is None else state.clone()
                                output, new_state = conv(x[:, offset:offset + length], state)
                                if state is not None:
                                    torch.testing.assert_close(state, old_state, atol=0, rtol=0)
                                parts.append(output)
                                state, offset = new_state, offset + length
                            # 不同长度卷积可能选用不同浮点计算路径，按精度设定跨路径容限。
                            tolerance = 1e-6 if dtype == torch.float32 else 1e-2
                            torch.testing.assert_close(torch.cat(parts, dim=1), whole,
                                                       atol=tolerance, rtol=tolerance)
                            torch.testing.assert_close(state, whole_state, atol=0, rtol=0)

    def test_invalid_state_fails(self):
        conv = Qwen35CausalConv1d(2, 4)
        with self.assertRaises(ValueError):
            conv(torch.zeros(1, 0, 2))
        with self.assertRaises(ValueError):
            conv(torch.zeros(1, 2, 2), torch.zeros(1, 2, 3))


@unittest.skipIf(torch_causal_conv1d_update is None, "官方对齐需要 .venv-qwen35-ref 环境")
class CausalConvReferenceTests(ConvTestCase):
    @torch.inference_mode()
    def test_update_matches_official_function(self):
        torch.manual_seed(1)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                for length in (1, 2, 7):
                    for bias in (False, True):
                        with self.subTest(device=device, dtype=dtype, length=length, bias=bias):
                            conv = Qwen35CausalConv1d(12, 4, bias=bias, device=device, dtype=dtype)
                            x = torch.randn(2, length, 12, device=device, dtype=dtype)
                            state = torch.randn(2, 12, 4, device=device, dtype=dtype)
                            original, ref_state = state.clone(), state.clone()
                            actual, next_state = conv(x, state)
                            expected = torch_causal_conv1d_update(x.transpose(1, 2), ref_state,
                                                                 conv.weight.squeeze(1), conv.bias)
                            torch.testing.assert_close(actual, expected.transpose(1, 2), atol=0, rtol=0)
                            torch.testing.assert_close(next_state, ref_state, atol=0, rtol=0)
                            torch.testing.assert_close(state, original, atol=0, rtol=0)

    @torch.inference_mode()
    def test_real_layers_prefill_state_matches_saved_baseline(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/Qwen3.5-0.8B-reference"
        files = sorted(checkpoint.glob("*.safetensors"))
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not files or not baseline.exists() or not torch.cuda.is_available():
            self.skipTest("需要真实权重、FP32基线和CUDA")
        config = json.loads((checkpoint / "config.json").read_text())["text_config"]
        width = config["linear_conv_kernel_dim"]
        checked = 0
        with safe_open(baseline, framework="pt", device="cpu") as states:
            for layer, kind in enumerate(config["layer_types"]):
                if kind != "linear_attention":
                    continue
                prefix = f"model.language_model.layers.{layer}."
                names = ["input_layernorm.weight", "linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight"]
                weights = {}
                for file in files:
                    with safe_open(file, framework="pt", device="cpu") as f:
                        available = set(f.keys())
                        for name in names:
                            if prefix + name in available:
                                weights[name] = f.get_tensor(prefix + name).float().cuda()
                hidden = states.get_tensor(f"hidden_states.{layer}").cuda()
                norm = Qwen35RMSNorm(config["hidden_size"], config["rms_norm_eps"]).cuda()
                norm.weight.copy_(weights["input_layernorm.weight"])
                mixed = torch.nn.functional.linear(norm(hidden), weights["linear_attn.in_proj_qkv.weight"])
                conv = Qwen35CausalConv1d(mixed.size(-1), width, device="cuda", dtype=torch.float32)
                conv.weight.copy_(weights["linear_attn.conv1d.weight"])
                whole, state = conv(mixed)
                expected_state = states.get_tensor(f"cache.prefill.conv_states.{layer}").cuda()
                with self.subTest(layer=layer):
                    torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
                    left, old_state = conv(mixed[:, :2])
                    right, final_state = conv(mixed[:, 2:], old_state)
                    torch.testing.assert_close(torch.cat((left, right), dim=1), whole, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(final_state, state, atol=0, rtol=0)
                checked += 1
        self.assertEqual(checked, 18)


if __name__ == "__main__":
    unittest.main()
