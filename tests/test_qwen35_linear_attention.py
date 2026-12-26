import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from safetensors import safe_open

from nanovllm.layers.qwen35_linear_attention import Qwen35GatedDeltaNet, Qwen35DeltaState
from nanovllm.layers.qwen35_norm import Qwen35RMSNorm

try:
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet, Qwen3_5DynamicCache
except ImportError:
    Qwen3_5GatedDeltaNet = None


def small_config(value_heads=2):
    return SimpleNamespace(
        hidden_size=32, hidden_act="silu", rms_norm_eps=1e-6,
        linear_num_key_heads=2, linear_num_value_heads=value_heads,
        linear_key_head_dim=8, linear_value_head_dim=6, linear_conv_kernel_dim=4,
    )


class LinearTestCase(unittest.TestCase):
    def setUp(self):
        self.old_cudnn_tf32, self.old_matmul_tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(0)

    def tearDown(self):
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = self.old_cudnn_tf32, self.old_matmul_tf32


class LinearAttentionSemanticsTests(LinearTestCase):
    @torch.inference_mode()
    def test_causal_and_both_states_continue(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(device=device, dtype=dtype):
                    model = Qwen35GatedDeltaNet(small_config(4), device=device, dtype=dtype).eval()
                    x = torch.randn(2, 7, 32, device=device, dtype=dtype)
                    whole, whole_state = model(x)
                    changed = x.clone()
                    changed[:, 4:] += 10
                    altered, _ = model(changed)
                    torch.testing.assert_close(whole[:, :4], altered[:, :4], atol=0, rtol=0)
                    tolerance = 2e-5 if dtype == torch.float32 else 2e-2
                    for lengths in ([1] * 7, [2, 3, 2]):
                        state, offset, pieces = None, 0, []
                        for length in lengths:
                            old = None if state is None else (state.conv.clone(), state.recurrent.clone())
                            output, new_state = model(x[:, offset:offset + length], state)
                            if old is not None:
                                torch.testing.assert_close(state.conv, old[0], atol=0, rtol=0)
                                torch.testing.assert_close(state.recurrent, old[1], atol=0, rtol=0)
                            state, offset = new_state, offset + length
                            pieces.append(output)
                        torch.testing.assert_close(torch.cat(pieces, dim=1), whole, atol=tolerance, rtol=tolerance)
                        torch.testing.assert_close(state.conv, whole_state.conv, atol=tolerance, rtol=tolerance)
                        torch.testing.assert_close(state.recurrent, whole_state.recurrent, atol=tolerance, rtol=tolerance)
                    self.assertEqual(whole_state.conv.shape, (2, 56, 4))
                    self.assertEqual(whole_state.recurrent.shape, (2, 4, 8, 6))
                    self.assertEqual(whole_state.conv.dtype, dtype)
                    self.assertEqual(whole_state.recurrent.dtype, torch.float32)
                    self.assertEqual(model.A_log.dtype, torch.float32)
                    self.assertEqual(model.norm.weight.dtype, torch.float32)
                    separate, no_state = model(x, use_cache=False)
                    torch.testing.assert_close(separate, whole, atol=0, rtol=0)
                    self.assertIsNone(no_state)

    def test_missing_state_or_lowered_precision_fails(self):
        model = Qwen35GatedDeltaNet(small_config())
        x = torch.randn(1, 2, 32)
        with self.assertRaises(ValueError):
            model(x, (torch.zeros(1), torch.zeros(1)))
        with self.assertRaises(ValueError):
            model(x, Qwen35DeltaState(torch.zeros(1), None))
        with self.assertRaises(ValueError):
            model.bfloat16()(x.bfloat16())


@unittest.skipIf(Qwen3_5GatedDeltaNet is None, "官方对齐需要 .venv-qwen35-ref 环境")
class LinearAttentionReferenceTests(LinearTestCase):
    @staticmethod
    def make_reference(config, layer, device, dtype):
        ref = Qwen3_5GatedDeltaNet(config, layer).to(device).eval()
        # 有意识保留检查点的A_log和门控Norm为FP32，而不是整体.to(BF16)。
        for module in ref.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
                module.to(dtype=dtype)
        ref.dt_bias = torch.nn.Parameter(ref.dt_bias.to(dtype))
        cache = Qwen3_5DynamicCache(config)
        # 隔离单层测试：令该层代表完整模型最后完成更新的线性层。
        cache.last_linear_layer = layer
        return ref, cache

    @torch.inference_mode()
    def test_prefill_then_decode_matches_official(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                for value_heads in (2, 4):
                    with self.subTest(device=device, dtype=dtype, value_heads=value_heads):
                        cfg = Qwen3_5TextConfig(**vars(small_config(value_heads)), num_hidden_layers=2,
                                               layer_types=["linear_attention", "full_attention"])
                        ref, cache = self.make_reference(cfg, 0, device, dtype)
                        own = Qwen35GatedDeltaNet(cfg, device=device, dtype=dtype).eval()
                        own.load_state_dict(ref.state_dict(), strict=True)
                        x = torch.randn(2, 5, 32, device=device, dtype=dtype)
                        state, offset = None, 0
                        for length in (3, 1, 1):
                            part = x[:, offset:offset + length]
                            actual, state = own(part, state)
                            expected = ref(part, cache_params=cache,
                                           cache_position=torch.arange(offset, offset + length, device=device))
                            tolerance = 2e-5 if dtype == torch.float32 else 2e-2
                            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                            torch.testing.assert_close(state.conv, cache.conv_states[0], atol=0, rtol=0)
                            torch.testing.assert_close(state.recurrent, cache.recurrent_states[0], atol=2e-5, rtol=2e-5)
                            offset += length

    @torch.inference_mode()
    def test_real_eighteen_layers_output_and_state(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/Qwen3.5-0.8B-reference"
        files = sorted(checkpoint.glob("*.safetensors"))
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not files or not baseline.exists() or not torch.cuda.is_available():
            self.skipTest("需要真实权重、FP32基线和CUDA")
        cfg = Qwen3_5TextConfig(**json.loads((checkpoint / "config.json").read_text())["text_config"])
        checked = 0
        with safe_open(baseline, framework="pt", device="cpu") as states:
            for layer, kind in enumerate(cfg.layer_types):
                if kind != "linear_attention":
                    continue
                prefix = f"model.language_model.layers.{layer}.linear_attn."
                weights = {}
                input_norm_weight = None
                for file in files:
                    with safe_open(file, framework="pt", device="cpu") as f:
                        for name in f.keys():
                            if name.startswith(prefix):
                                weights[name[len(prefix):]] = f.get_tensor(name)
                            if name == f"model.language_model.layers.{layer}.input_layernorm.weight":
                                input_norm_weight = f.get_tensor(name)
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(layer=layer, dtype=dtype):
                        ref, cache = self.make_reference(cfg, layer, "cuda", dtype)
                        own = Qwen35GatedDeltaNet(cfg, device="cuda", dtype=dtype).eval()
                        ref.load_state_dict(weights, strict=True)
                        own.load_state_dict(weights, strict=True)
                        norm = Qwen35RMSNorm(cfg.hidden_size, cfg.rms_norm_eps).to(device="cuda", dtype=dtype)
                        norm.weight.copy_(input_norm_weight)
                        x = norm(states.get_tensor(f"hidden_states.{layer}").to(device="cuda", dtype=dtype))
                        actual, state = own(x)
                        expected = ref(x, cache_params=cache, cache_position=torch.arange(x.size(1), device="cuda"))
                        tolerance = 2e-5 if dtype == torch.float32 else 2e-2
                        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                        torch.testing.assert_close(state.conv, cache.conv_states[layer], atol=0, rtol=0)
                        torch.testing.assert_close(state.recurrent, cache.recurrent_states[layer], atol=1e-5, rtol=1e-4)
                        if dtype == torch.float32:
                            torch.testing.assert_close(state.conv, states.get_tensor(f"cache.prefill.conv_states.{layer}").cuda(), atol=0, rtol=0)
                            torch.testing.assert_close(state.recurrent, states.get_tensor(f"cache.prefill.recurrent_states.{layer}").cuda(), atol=1e-5, rtol=1e-4)
                        # 继续一个token，验证真实参数下两种状态一起接入Decode。
                        decoded, decoded_state = own(x[:, -1:], state)
                        decoded_ref = ref(x[:, -1:], cache_params=cache,
                                          cache_position=torch.tensor([x.size(1)], device="cuda"))
                        torch.testing.assert_close(decoded, decoded_ref, atol=tolerance, rtol=tolerance)
                        torch.testing.assert_close(decoded_state.conv, cache.conv_states[layer], atol=0, rtol=0)
                        torch.testing.assert_close(decoded_state.recurrent, cache.recurrent_states[layer], atol=1e-5, rtol=1e-4)
                checked += 1
        self.assertEqual(checked, 18)


if __name__ == "__main__":
    unittest.main()
