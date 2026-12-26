from copy import deepcopy
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.qwen35_distributed import encode_sequences, decode_sequences
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.qwen35_packed_linear import fuse_projections
from nanovllm.layers.qwen35_packed_delta import (
    packed_recurrence,
    linear_attention_packed,
)
from nanovllm.layers.qwen35_packed_attention import flash_packed_attention
from nanovllm.layers.qwen35_linear_attention import (
    Qwen35GatedDeltaNet,
    Qwen35DeltaState,
)
from nanovllm.layers.qwen35_delta import gated_delta_rule
from nanovllm.layers.qwen35_paged_kv import Qwen35PagedKVPool
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.sampling_params import SamplingParams
from test_qwen35_engine import tiny_config
from test_qwen35_multimodal import payload
from test_qwen35_flash_attention import expected_attention


class PackedOptimizationsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    @torch.inference_mode()
    def test_physical_fusion_bias_numerics_and_checkpoint_roundtrip(self):
        cfg = tiny_config()
        cfg.attention_bias = True
        original = Qwen35ForCausalLM(cfg).eval()
        packed = fuse_projections(deepcopy(original))
        a, b = original.model.layers[1].self_attn, packed.model.layers[1].self_attn
        torch.testing.assert_close(
            b.qkv_proj.weight,
            torch.cat((a.q_proj.weight, a.k_proj.weight, a.v_proj.weight)),
            rtol=0,
            atol=0,
        )
        self.assertFalse(hasattr(b, "q_proj"))
        x = torch.tensor([[1, 2, 3]])
        with (
            patch.object(b.qkv_proj, "forward", wraps=b.qkv_proj.forward) as qkv,
            patch.object(
                packed.model.layers[1].mlp.gate_up_proj,
                "forward",
                wraps=packed.model.layers[1].mlp.gate_up_proj.forward,
            ) as mlp,
        ):
            expected = original(x)
            actual = packed(x)
            self.assertEqual(qkv.call_count, 1)
            self.assertEqual(mlp.call_count, 1)
        torch.testing.assert_close(actual.logits, expected.logits, atol=3e-5, rtol=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            save_file(
                {n: p.detach().clone() for n, p in packed.named_parameters()},
                Path(tmp) / "model.safetensors",
            )
            restored = Qwen35ForCausalLM(cfg).eval()
            restored.load_weights(tmp)
            torch.testing.assert_close(
                restored(x).logits, expected.logits, rtol=0, atol=0
            )

    def test_no_padding_at_model_or_projection_and_mixed_lengths(self):
        model = Qwen35ForCausalLM(tiny_config()).eval()
        baseline = Qwen35Engine(
            deepcopy(model),
            batching=False,
            fused_projections=False,
            greedy=True,
            use_paged_kv=True,
        )
        packed = Qwen35Engine(model, greedy=True, use_paged_kv=True)
        shapes = []
        hook = model.register_forward_pre_hook(
            lambda module, args: shapes.append(list(args[0].shape))
        )
        try:
            prompts = [[1], [2, 3, 4, 5, 6, 7, 8], [9, 10]]
            sp = SamplingParams(max_tokens=3, ignore_eos=True)
            expected = baseline.generate(prompts, sp)
            with patch(
                "torch.nn.functional.pad", side_effect=AssertionError("不得补齐token")
            ):
                actual = packed.generate(prompts, sp)
            self.assertEqual(shapes[0], [10])
            self.assertTrue(all(len(s) == 1 for s in shapes))
            self.assertEqual(
                [r["token_ids"] for r in actual], [r["token_ids"] for r in expected]
            )
            self.assertTrue(packed.cache_stats()["packed_batching"])
        finally:
            hook.remove()
            packed.close()
            baseline.close()

    def test_decode_message_size_does_not_grow_with_history_or_image_features(self):
        p = payload()
        metadata = {}
        seq = Sequence(p.token_ids)
        seq.multimodal_input = p
        seq.num_scheduled_tokens = 3
        first = encode_sequences([seq], True)
        self.assertEqual(len(first[0]["token_ids"]), 3)
        restored = decode_sequences(first, True, metadata)[0]
        self.assertEqual(restored[0:3], seq.token_ids[:3])
        self.assertEqual(metadata[seq.seq_id], p.rope_delta)
        seq.num_cached_tokens = 100000
        seq.num_tokens = 100001
        seq.num_scheduled_tokens = 1
        seq.token_ids = [1] * 100000 + [7]
        message = encode_sequences([seq], False)
        self.assertEqual(message[0]["token_ids"], [7])
        self.assertNotIn("step_input", message[0])
        self.assertNotIn("multimodal_input", message[0])
        self.assertLess(len(pickle.dumps(message)), 250)
        worker = decode_sequences(message, False, metadata)[0]
        self.assertEqual(worker[100000:100001], [7])
        self.assertTrue((worker.step_input.positions == 100000 + p.rope_delta).all())
        self.assertIsNone(worker.step_input.image_features)

    @torch.inference_mode()
    def test_cuda_packed_recurrence_variable_lengths_and_states(self):
        if not torch.cuda.is_available():
            self.skipTest("需要CUDA/Triton")
        lengths = [1, 7, 3]
        n = sum(lengths)
        heads = 2
        dk = 8
        dv = 6
        cu = torch.tensor([0, 1, 8, 11], device="cuda", dtype=torch.int32)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            q = torch.randn(n, heads, dk, device="cuda", dtype=dtype) * 0.2
            k = torch.randn_like(q)
            v = torch.randn(n, heads, dv, device="cuda", dtype=dtype)
            g = -torch.rand(n, heads, device="cuda")
            beta = torch.rand(n, heads, device="cuda", dtype=dtype)
            initial = torch.randn(3, heads, dk, dv, device="cuda") * 0.1
            old = initial.clone()
            actual, states = packed_recurrence(q, k, v, g, beta, initial, cu, lengths)
            outputs, expected = [], []
            offset = 0
            for i, count in enumerate(lengths):
                out, state = gated_delta_rule(
                    q[offset : offset + count][None],
                    k[offset : offset + count][None],
                    v[offset : offset + count][None],
                    g[offset : offset + count][None],
                    beta[offset : offset + count][None],
                    initial[i : i + 1],
                )
                outputs.append(out[0])
                expected.append(state)
                offset += count
            torch.testing.assert_close(
                actual,
                torch.cat(outputs),
                atol=3e-6 if dtype == torch.float32 else 0.01,
                rtol=0.01,
            )
            torch.testing.assert_close(
                states, torch.cat(expected), atol=3e-6, rtol=1e-4
            )
            torch.testing.assert_close(initial, old, rtol=0, atol=0)

    @torch.inference_mode()
    def test_cuda_conv_and_delta_combination_matches_separate_rows(self):
        if not torch.cuda.is_available():
            self.skipTest("需要CUDA/Triton")
        layer = Qwen35GatedDeltaNet(
            tiny_config(), device="cuda", dtype=torch.bfloat16
        ).eval()
        lengths = [2, 1, 5]
        cu = torch.tensor([0, 2, 3, 8], device="cuda", dtype=torch.int32)
        owner = torch.repeat_interleave(
            torch.arange(3, device="cuda"), torch.tensor(lengths, device="cuda")
        )
        x = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
        states = [
            None,
            Qwen35DeltaState(
                torch.randn(1, layer.conv_dim, 4, device="cuda", dtype=x.dtype),
                torch.randn(
                    1,
                    layer.num_v_heads,
                    layer.head_k_dim,
                    layer.head_v_dim,
                    device="cuda",
                )
                * 0.1,
            ),
            None,
        ]
        actual, new = linear_attention_packed(layer, x, states, lengths, cu, owner)
        offset = 0
        for i, n in enumerate(lengths):
            out, expected = layer(x[offset : offset + n][None], states[i])
            torch.testing.assert_close(
                actual[offset : offset + n], out[0], atol=0.015, rtol=0.03
            )
            torch.testing.assert_close(new[i].conv, expected.conv, rtol=0, atol=0)
            torch.testing.assert_close(
                new[i].recurrent, expected.recurrent, atol=0.006, rtol=0.03
            )
            offset += n

    @torch.inference_mode()
    def test_flash_packed_gqa_lse_merge_and_empty_history(self):
        if not torch.cuda.is_available():
            self.skipTest("需要CUDA")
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
        for lengths in ([3, 1], [1, 1]):
            n = sum(lengths)
            q = torch.randn(n, 4, 16, device="cuda", dtype=dtype)
            k = torch.randn(n, 2, 16, device="cuda", dtype=dtype)
            v = torch.randn_like(k)
            cu = torch.tensor([0, lengths[0], n], device="cuda", dtype=torch.int32)
            owner = torch.repeat_interleave(
                torch.arange(2, device="cuda"), torch.tensor(lengths, device="cuda")
            )
            with patch.object(pool, "read", side_effect=AssertionError("不得重建历史")):
                actual = flash_packed_attention(
                    q, k, v, [handle, None], lengths, cu, owner, 0.25
                )
            offset = 0
            for i, count in enumerate(lengths):
                keys = k[offset : offset + count][None]
                values = v[offset : offset + count][None]
                if i == 0:
                    keys = torch.cat((oldk, keys), 1)
                    values = torch.cat((oldv, values), 1)
                expected = expected_attention(
                    q[offset : offset + count][None], keys, values, 260 if i == 0 else 0
                )
                torch.testing.assert_close(
                    actual[offset : offset + count].float(),
                    expected[0],
                    atol=0.02,
                    rtol=0.03,
                )
                offset += count
        pool.close()


if __name__ == "__main__":
    unittest.main()
