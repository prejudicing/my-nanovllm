import unittest

import torch

from nanovllm.layers.qwen35_rope import Qwen35TextRotaryEmbedding

try:
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb,
    )
except ImportError:
    Qwen3_5TextRotaryEmbedding = None


class TextRopeSemanticsTests(unittest.TestCase):
    def test_zero_position_is_identity_and_tail_is_unchanged(self):
        rope = Qwen35TextRotaryEmbedding(256)
        self.assertEqual(rope.rotary_dim, 64)
        q, k = torch.randn(3, 8, 256), torch.randn(3, 2, 256)
        q_original, k_original = q.clone(), k.clone()
        actual_q, actual_k = rope(torch.tensor([0, 1, 100]), q, k)
        torch.testing.assert_close(actual_q[0], q[0], atol=0, rtol=0)
        torch.testing.assert_close(actual_k[0], k[0], atol=0, rtol=0)
        torch.testing.assert_close(actual_q[..., 64:], q[..., 64:], atol=0, rtol=0)
        torch.testing.assert_close(actual_k[..., 64:], k[..., 64:], atol=0, rtol=0)
        torch.testing.assert_close(q, q_original, atol=0, rtol=0)
        torch.testing.assert_close(k, k_original, atol=0, rtol=0)

    def test_flattened_requests_can_restart_positions(self):
        rope = Qwen35TextRotaryEmbedding(8, partial_rotary_factor=0.5)
        q = torch.randn(1, 2, 8).expand(4, -1, -1)
        k = torch.randn(1, 1, 8).expand(4, -1, -1)
        result_q, result_k = rope(torch.tensor([0, 1, 0, 1]), q, k)
        torch.testing.assert_close(result_q[:2], result_q[2:], atol=0, rtol=0)
        torch.testing.assert_close(result_k[:2], result_k[2:], atol=0, rtol=0)

    def test_chunking_does_not_reset_absolute_positions(self):
        rope = Qwen35TextRotaryEmbedding(256)
        q, k = torch.randn(7, 8, 256), torch.randn(7, 2, 256)
        positions = torch.arange(100, 107)
        whole_q, whole_k = rope(positions, q, k)
        first_q, first_k = rope(positions[:3], q[:3], k[:3])
        last_q, last_k = rope(positions[3:], q[3:], k[3:])
        torch.testing.assert_close(torch.cat((first_q, last_q)), whole_q, atol=0, rtol=0)
        torch.testing.assert_close(torch.cat((first_k, last_k)), whole_k, atol=0, rtol=0)

    def test_unsupported_settings_fail_explicitly(self):
        for kwargs in ({"head_dim": 0}, {"head_dim": 8, "partial_rotary_factor": 0},
                       {"head_dim": 8, "partial_rotary_factor": 0.375},
                       {"head_dim": 8, "rope_type": "dynamic"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Qwen35TextRotaryEmbedding(**kwargs)
        rope = Qwen35TextRotaryEmbedding(256)
        with self.assertRaises(ValueError):
            rope.cos_sin(torch.zeros(3, 1, 5), torch.float32)
        with self.assertRaises(ValueError):
            rope(torch.arange(4), torch.randn(5, 8, 256), torch.randn(5, 2, 256))
        with self.assertRaises(ValueError):
            rope.bfloat16().cos_sin(torch.arange(5), torch.bfloat16)


@unittest.skipIf(Qwen3_5TextRotaryEmbedding is None, "官方对齐需要 .venv-qwen35-ref 环境")
class TextRopeReferenceTests(unittest.TestCase):
    def test_cos_sin_and_rotated_gqa_heads(self):
        torch.manual_seed(0)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                for factor in (0.25, 0.5, 1.0):
                    config = Qwen3_5TextConfig(
                        head_dim=256, rope_parameters={
                            "rope_type": "default", "rope_theta": 10000000.,
                            "partial_rotary_factor": factor, "mrope_section": [11, 11, 10],
                        },
                    )
                    own = Qwen35TextRotaryEmbedding.from_config(config, device=device)
                    ref = Qwen3_5TextRotaryEmbedding(config, device=device)
                    for batched in (False, True):
                        for noncontiguous in (False, True):
                            with self.subTest(device=device, dtype=dtype, factor=factor,
                                              batched=batched, noncontiguous=noncontiguous):
                                # 两条请求的位置不同，包含接近配置上限的绝对位置。
                                positions = torch.tensor([[0, 1, 2, 4096, 262143], [5, 6, 7, 8, 9]], device=device)
                                q = torch.randn(2, 5, 8, 512, device=device, dtype=dtype)[..., ::2]
                                k = torch.randn(2, 5, 2, 512, device=device, dtype=dtype)[..., ::2]
                                if not noncontiguous:
                                    q, k = q.contiguous(), k.contiguous()
                                cos_ref, sin_ref = ref(q, positions)
                                q_ref, k_ref = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos_ref, sin_ref)
                                if batched:
                                    q_in, k_in, pos_in = q, k, positions
                                    expected_q, expected_k = q_ref.transpose(1, 2), k_ref.transpose(1, 2)
                                    expected_cos, expected_sin = cos_ref, sin_ref
                                else:
                                    q_in, k_in, pos_in = q[0], k[0], positions[0]
                                    expected_q, expected_k = q_ref[0].transpose(0, 1), k_ref[0].transpose(0, 1)
                                    expected_cos, expected_sin = cos_ref[0], sin_ref[0]
                                cos, sin = own.cos_sin(pos_in, dtype)
                                actual_q, actual_k = own(pos_in, q_in, k_in)
                                for actual, expected in ((cos, expected_cos), (sin, expected_sin),
                                                         (actual_q, expected_q), (actual_k, expected_k)):
                                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                                self.assertEqual(actual_q.dtype, dtype)


if __name__ == "__main__":
    unittest.main()
