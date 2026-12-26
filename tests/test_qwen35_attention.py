import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from safetensors import safe_open

from nanovllm.layers.qwen35_attention import Qwen35FullAttention

try:
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5Attention, Qwen3_5DynamicCache, Qwen3_5TextRotaryEmbedding,
    )
except ImportError:
    Qwen3_5Attention = None


def small_config():
    return SimpleNamespace(
        hidden_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        attention_bias=False, attention_dropout=0.0, rms_norm_eps=1e-6,
        attn_output_gate=True,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.,
                         "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
    )


class FullAttentionSemanticsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_causality_and_cache_isolation(self):
        torch.manual_seed(0)
        model = Qwen35FullAttention(small_config()).eval()
        x = torch.randn(1, 5, 32)
        positions = torch.arange(5).unsqueeze(0)
        whole, _ = model(x, positions)
        changed = x.clone()
        changed[:, 3:] += 100
        altered, _ = model(changed, positions)
        torch.testing.assert_close(whole[:, :3], altered[:, :3], atol=0, rtol=0)
        first, cache = model(x[:, :3], positions[:, :3])
        old_key, old_value = cache[0].clone(), cache[1].clone()
        last, new_cache = model(x[:, 3:], positions[:, 3:], cache)
        torch.testing.assert_close(torch.cat((first, last), dim=1), whole, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(cache[0], old_key, atol=0, rtol=0)
        torch.testing.assert_close(cache[1], old_value, atol=0, rtol=0)
        self.assertEqual(new_cache[0].shape, (1, 2, 5, 16))
        _, no_cache = model(x[:, 3:], positions[:, 3:], cache, use_cache=False)
        self.assertIsNone(no_cache)
        # 另一条请求不传缓存，就从自己的空状态开始。
        separate, _ = model(x, positions)
        torch.testing.assert_close(separate, whole, atol=0, rtol=0)

    def test_bad_cache_or_positions_fail(self):
        model = Qwen35FullAttention(small_config())
        x = torch.randn(1, 2, 32)
        with self.assertRaises(ValueError):
            model(x, torch.arange(2))
        with self.assertRaises(ValueError):
            model(x, torch.arange(2).unsqueeze(0), (torch.zeros(1, 4, 3, 16), torch.zeros(1, 4, 3, 16)))


@unittest.skipIf(Qwen3_5Attention is None, "官方对齐需要 .venv-qwen35-ref 环境")
class FullAttentionReferenceTests(unittest.TestCase):
    @staticmethod
    def reference_forward(model, rope, x, positions, cache, layer=3):
        past = cache.get_seq_length(layer)
        length = x.size(1)
        # 与实现独立构造遮罩，支持历史长度偏移。
        mask = torch.triu(torch.full((length, past + length), torch.finfo(x.dtype).min,
                                    device=x.device, dtype=x.dtype), diagonal=past + 1)
        output, _ = model(x, position_embeddings=rope(x, positions),
                          attention_mask=mask[None, None], past_key_values=cache)
        return output

    @torch.inference_mode()
    def test_prefill_decode_and_chunked_match_reference(self):
        torch.manual_seed(0)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                for bias in (False, True):
                    with self.subTest(device=device, dtype=dtype, bias=bias):
                        config = Qwen3_5TextConfig(**vars(small_config()), num_hidden_layers=4,
                                                  layer_types=["linear_attention"] * 3 + ["full_attention"])
                        config.attention_bias = bias
                        config._attn_implementation = "eager"
                        ref = Qwen3_5Attention(config, 3).to(device=device, dtype=dtype).eval()
                        ref.q_norm.weight.uniform_(-0.3, 0.3)
                        ref.k_norm.weight.uniform_(-0.3, 0.3)
                        own = Qwen35FullAttention(config, device=device, dtype=dtype).eval()
                        own.load_state_dict(ref.state_dict(), strict=True)
                        rope = Qwen3_5TextRotaryEmbedding(config, device=device)
                        x = torch.randn(2, 6, 32, device=device, dtype=dtype)
                        positions = torch.tensor([[100, 101, 102, 103, 104, 105], [3, 4, 5, 6, 7, 8]], device=device)
                        # 整段、逐token以及3+2+1三个分块，逐次比较输出和缓存。
                        for lengths in ([6], [1] * 6, [3, 2, 1]):
                            own_cache = None
                            ref_cache = Qwen3_5DynamicCache(config)
                            offset = 0
                            for length in lengths:
                                part = x[:, offset:offset + length]
                                pos = positions[:, offset:offset + length]
                                actual, own_cache = own(part, pos, own_cache)
                                expected = self.reference_forward(ref, rope, part, pos, ref_cache)
                                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                                torch.testing.assert_close(own_cache[0], ref_cache.key_cache[3], atol=0, rtol=0)
                                torch.testing.assert_close(own_cache[1], ref_cache.value_cache[3], atol=0, rtol=0)
                                offset += length

    @torch.inference_mode()
    def test_real_checkpoint_full_attention_layers(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/Qwen3.5-0.8B-reference"
        files = sorted(checkpoint.glob("*.safetensors"))
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not files or not baseline.exists():
            self.skipTest("需要本地检查点及FP32参考隐藏状态")
        if not torch.cuda.is_available():
            self.skipTest("真实模型层测试使用CUDA，随机模型另覆盖CPU")
        config = Qwen3_5TextConfig(**json.loads((checkpoint / "config.json").read_text())["text_config"])
        config._attn_implementation = "eager"
        with safe_open(baseline, framework="pt", device="cpu") as states:
            length = states.get_tensor("input_ids").size(1)
            positions = torch.arange(length, device="cuda").unsqueeze(0)
            for layer, kind in enumerate(config.layer_types):
                if kind != "full_attention":
                    continue
                prefix = f"model.language_model.layers.{layer}.self_attn."
                weights = {}
                for file in files:
                    with safe_open(file, framework="pt", device="cpu") as f:
                        weights.update({name[len(prefix):]: f.get_tensor(name) for name in f.keys() if name.startswith(prefix)})
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(layer=layer, dtype=dtype):
                        ref = Qwen3_5Attention(config, layer).to(device="cuda", dtype=dtype).eval()
                        own = Qwen35FullAttention(config, device="cuda", dtype=dtype).eval()
                        ref.load_state_dict(weights, strict=True)
                        own.load_state_dict(weights, strict=True)
                        # 使用真实层边界隐藏状态作为输入；本测试隔离Attention，不包含Decoder的输入Norm。
                        x = states.get_tensor(f"hidden_states.{layer}").to(device="cuda", dtype=dtype)
                        rope = Qwen3_5TextRotaryEmbedding(config, device="cuda")
                        actual, actual_cache = own(x, positions)
                        cache = Qwen3_5DynamicCache(config)
                        expected = self.reference_forward(ref, rope, x, positions, cache, layer)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        torch.testing.assert_close(actual_cache[0], cache.key_cache[layer], atol=0, rtol=0)
                        torch.testing.assert_close(actual_cache[1], cache.value_cache[layer], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
