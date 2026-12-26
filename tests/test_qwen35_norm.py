from pathlib import Path
import unittest

import torch
from safetensors import safe_open

from nanovllm.layers.qwen35_norm import Qwen35RMSNorm, Qwen35RMSNormGated

try:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNorm, Qwen3_5RMSNormGated,
    )
except ImportError:
    Qwen3_5RMSNorm = None


class NormSemanticsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_offset_weight_and_no_input_mutation(self):
        norm = Qwen35RMSNorm(2, eps=0)
        x = torch.tensor([[3., 4.]])
        original = x.clone()
        # 初始 weight=0 仍需输出有效归一化结果，而非全零。
        expected = x / torch.sqrt(torch.tensor(12.5))
        torch.testing.assert_close(norm(x), expected)
        norm.weight.fill_(1)
        torch.testing.assert_close(norm(x), 2 * expected)
        torch.testing.assert_close(x, original, atol=0, rtol=0)

    @torch.inference_mode()
    def test_gate_zero_and_zero_input(self):
        x = torch.randn(2, 3, 128)
        gated = Qwen35RMSNormGated(128)
        self.assertTrue(torch.equal(gated(x, torch.zeros_like(x)), torch.zeros_like(x)))
        self.assertTrue(torch.equal(gated(torch.zeros_like(x), x), torch.zeros_like(x)))
        self.assertTrue(torch.equal(Qwen35RMSNorm(128)(torch.zeros_like(x)), torch.zeros_like(x)))


@unittest.skipIf(Qwen3_5RMSNorm is None, "官方对齐需要 .venv-qwen35-ref 环境")
class NormReferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_random_inputs_match_reference(self):
        torch.manual_seed(0)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for dtype in (torch.float32, torch.bfloat16):
                for weight_dtype in (torch.float32, torch.bfloat16):
                    for dim in (128, 256, 1024):
                        for noncontiguous in (False, True):
                            with self.subTest(device=device, dtype=dtype, weight_dtype=weight_dtype,
                                              dim=dim, noncontiguous=noncontiguous):
                                x = torch.randn(2, dim, 3, device=device, dtype=dtype).transpose(1, 2)
                                if not noncontiguous:
                                    x = x.contiguous()
                                gate = torch.randn_like(x)
                                original, gate_original = x.clone(), gate.clone()
                                weight = torch.randn(dim, device=device, dtype=weight_dtype)
                                for own_class, ref_class, gated in (
                                    (Qwen35RMSNorm, Qwen3_5RMSNorm, False),
                                    (Qwen35RMSNormGated, Qwen3_5RMSNormGated, True),
                                ):
                                    own = own_class(dim).to(device=device, dtype=weight_dtype)
                                    ref = ref_class(dim).to(device=device, dtype=weight_dtype)
                                    own.weight.copy_(weight)
                                    ref.weight.copy_(weight)
                                    actual = own(x, gate) if gated else own(x)
                                    expected = ref(x, gate) if gated else ref(x)
                                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                                    self.assertEqual(actual.dtype, x.dtype)
                                torch.testing.assert_close(x, original, atol=0, rtol=0)
                                torch.testing.assert_close(gate, gate_original, atol=0, rtol=0)

    @torch.inference_mode()
    def test_checkpoint_weights_match_reference(self):
        checkpoint = Path(__file__).resolve().parents[1] / "models/Qwen3.5-0.8B-reference"
        files = sorted(checkpoint.glob("*.safetensors"))
        if not files:
            self.skipTest("未下载真实检查点；随机输入对齐仍可运行")
        torch.manual_seed(1)
        count = 0
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as weights:
                for name in weights.keys():
                    if not name.startswith("model.language_model.") or not name.endswith(".weight"):
                        continue
                    gated = ".linear_attn.norm." in name
                    ordinary = name.endswith(("input_layernorm.weight", "post_attention_layernorm.weight",
                                              "q_norm.weight", "k_norm.weight")) or name == "model.language_model.norm.weight"
                    if not gated and not ordinary:
                        continue
                    weight = weights.get_tensor(name)
                    own_class = Qwen35RMSNormGated if gated else Qwen35RMSNorm
                    ref_class = Qwen3_5RMSNormGated if gated else Qwen3_5RMSNorm
                    own = own_class(weight.numel()).to(dtype=weight.dtype)
                    ref = ref_class(weight.numel()).to(dtype=weight.dtype)
                    own.weight.copy_(weight)
                    ref.weight.copy_(weight)
                    x = torch.randn(5, weight.numel(), dtype=torch.bfloat16)
                    gate = torch.randn_like(x)
                    actual = own(x, gate) if gated else own(x)
                    expected = ref(x, gate) if gated else ref(x)
                    with self.subTest(parameter=name):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    count += 1
        self.assertEqual(count, 79)


if __name__ == "__main__":
    unittest.main()
