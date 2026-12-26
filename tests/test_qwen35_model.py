import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nanovllm.models.qwen35 import Qwen35ForCausalLM, Qwen35ModelState

try:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5GatedDeltaNet
except ImportError:
    Qwen3_5ForCausalLM = None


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


class ModelTestCase(unittest.TestCase):
    def setUp(self):
        self.tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(0)

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.tf32


class TextModelSemanticsTests(ModelTestCase):
    @torch.inference_mode()
    def test_chunked_decode_and_hidden_boundaries(self):
        model = Qwen35ForCausalLM(tiny_config()).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5], [9, 8, 7, 6, 5]])
        whole = model(ids, output_hidden_states=True)
        self.assertEqual(len(whole.hidden_states), 3)
        self.assertEqual(whole.state.num_tokens, 5)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        for lengths in ([1] * 5, [2, 3]):
            offset, state, pieces = 0, None, []
            for length in lengths:
                part = model(ids[:, offset:offset + length], state=state)
                pieces.append(part.logits)
                state, offset = part.state, offset + length
            torch.testing.assert_close(torch.cat(pieces, dim=1), whole.logits, atol=2e-5, rtol=2e-5)
            self.assertEqual(state.num_tokens, 5)
        changed = ids.clone()
        changed[:, 3:] = 42
        torch.testing.assert_close(model(changed).logits[:, :3], whole.logits[:, :3], atol=0, rtol=0)
        no_cache = model(ids, use_cache=False)
        self.assertIsNone(no_cache.state)
        self.assertIsNone(no_cache.hidden_states)
        torch.testing.assert_close(no_cache.logits, whole.logits, atol=0, rtol=0)

    def test_invalid_model_state(self):
        model = Qwen35ForCausalLM(tiny_config()).eval()
        ids = torch.tensor([[1, 2]])
        with self.assertRaises(ValueError):
            model(ids, state=Qwen35ModelState((), 2))
        with self.assertRaises(ValueError):
            model(ids, state=Qwen35ModelState((None, None), 2))
        with torch.inference_mode():
            output = model(ids)
        with self.assertRaises(ValueError):
            model(ids, state=Qwen35ModelState(output.state.layers, 3))

    def test_strict_loader_and_shared_embeddings(self):
        source = Qwen35ForCausalLM(tiny_config())
        weights = {name.replace("model.", "model.language_model.", 1): value.detach().clone()
                   for name, value in source.state_dict().items() if name != "lm_head.weight"}
        weights["model.visual.dummy"] = torch.ones(1)
        weights["mtp.dummy"] = torch.ones(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(weights, str(path))
            loaded = Qwen35ForCausalLM(tiny_config())
            report = loaded.load_weights(directory)
            self.assertEqual(report["skipped"], {"vision": 1, "mtp": 1})
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            for name, tensor in source.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], tensor, atol=0, rtol=0)
            text_names = [name for name in weights if name.startswith("model.language_model.")]
            for kind in ("missing", "shape", "unknown", "inconsistent_shared"):
                bad = dict(weights)
                if kind == "missing":
                    bad.pop(text_names[0])
                elif kind == "shape":
                    bad[text_names[0]] = torch.ones(1)
                elif kind == "unknown":
                    bad["model.language_model.unknown.weight"] = torch.ones(1)
                else:
                    bad["lm_head.weight"] = torch.zeros_like(source.lm_head.weight)
                save_file(bad, str(path))
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    Qwen35ForCausalLM(tiny_config()).load_weights(directory)


@unittest.skipIf(Qwen3_5ForCausalLM is None, "官方对齐需要 .venv-qwen35-ref 环境")
class TextModelReferenceTests(ModelTestCase):
    @torch.inference_mode()
    def test_tiny_model_mixed_precision_prefill_and_decode(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(device=device, dtype=dtype):
                    config = Qwen3_5TextConfig(**vars(tiny_config()))
                    config._attn_implementation = "eager"
                    ref = Qwen3_5ForCausalLM(config).to(device).eval()
                    for module in ref.modules():
                        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Embedding, Qwen3_5RMSNorm)):
                            module.to(dtype=dtype)
                        if isinstance(module, Qwen3_5GatedDeltaNet):
                            module.dt_bias = torch.nn.Parameter(module.dt_bias.to(dtype))
                    own = Qwen35ForCausalLM(config, device=device, dtype=dtype).eval()
                    own.load_state_dict(ref.state_dict(), strict=True)
                    ids = torch.tensor([[1, 2, 3, 4, 5]], device=device)
                    actual = own(ids, output_hidden_states=True)
                    expected = ref(ids, use_cache=True, output_hidden_states=True)
                    tolerance = 3e-5 if dtype == torch.float32 else 2e-2
                    torch.testing.assert_close(actual.logits, expected.logits, atol=tolerance, rtol=tolerance)
                    for a, b in zip(actual.hidden_states, expected.hidden_states):
                        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
                    token = torch.tensor([[6]], device=device)
                    decoded = own(token, state=actual.state)
                    expected_decode = ref(token, past_key_values=expected.past_key_values, use_cache=True)
                    torch.testing.assert_close(decoded.logits, expected_decode.logits, atol=tolerance, rtol=tolerance)

    @torch.inference_mode()
    def test_real_fp32_model_against_saved_baseline(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/Qwen3.5-0.8B-reference"
        baseline = root / "artifacts/qwen35-reference-fp32/reference.safetensors"
        if not baseline.exists() or not list(checkpoint.glob("*.safetensors")) or not torch.cuda.is_available():
            self.skipTest("需要真实权重、FP32基线和CUDA")
        config = SimpleNamespace(**json.loads((checkpoint / "config.json").read_text())["text_config"])
        own = Qwen35ForCausalLM(config, device="cuda", dtype=torch.float32).eval()
        self.assertEqual(own.load_weights(checkpoint), {"loaded": 320, "skipped": {"vision": 153, "mtp": 15}})
        with safe_open(baseline, framework="pt", device="cpu") as saved:
            ids = saved.get_tensor("input_ids").cuda()
            whole = own(ids, output_hidden_states=True)
            self.assertEqual(len(whole.hidden_states), 25)
            for i, hidden in enumerate(whole.hidden_states):
                torch.testing.assert_close(hidden, saved.get_tensor(f"hidden_states.{i}").cuda(), atol=3e-5, rtol=1e-4)
            torch.testing.assert_close(whole.logits, saved.get_tensor("prefill_logits").cuda(), atol=3e-5, rtol=1e-4)
            decoded = own(saved.get_tensor("decode_input_ids").cuda(), state=whole.state)
            torch.testing.assert_close(decoded.logits, saved.get_tensor("decode_logits").cuda(), atol=3e-5, rtol=1e-4)
            first = own(ids[:, :2])
            second = own(ids[:, 2:], state=first.state)
            torch.testing.assert_close(second.logits, whole.logits[:, 2:], atol=3e-5, rtol=1e-4)

    @torch.inference_mode()
    def test_real_bf16_model_against_mixed_precision_baseline(self):
        root = Path(__file__).resolve().parents[1]
        checkpoint = root / "models/Qwen3.5-0.8B-reference"
        baseline = root / "artifacts/qwen35-reference-bf16-mixed/reference.safetensors"
        if not baseline.exists() or not list(checkpoint.glob("*.safetensors")) or not torch.cuda.is_available():
            self.skipTest("需要真实权重、混合精度BF16基线和CUDA")
        config = SimpleNamespace(**json.loads((checkpoint / "config.json").read_text())["text_config"])
        own = Qwen35ForCausalLM(config, device="cuda", dtype=torch.bfloat16).eval()
        own.load_weights(checkpoint)
        with safe_open(baseline, framework="pt", device="cpu") as saved:
            actual = own(saved.get_tensor("input_ids").cuda())
            expected = saved.get_tensor("prefill_logits").cuda()
            # 此短输入的回归预算，不作为所有模型/长度通用的数值容限。
            difference = (actual.logits.float() - expected).abs()
            self.assertLessEqual(difference.max().item(), 0.25)
            self.assertLessEqual(difference.mean().item(), 0.03)
            self.assertTrue(torch.equal(actual.logits.argmax(-1), expected.argmax(-1)))
            decoded = own(saved.get_tensor("decode_input_ids").cuda(), state=actual.state)
            expected_decode = saved.get_tensor("decode_logits").cuda()
            self.assertLessEqual((decoded.logits.float() - expected_decode).abs().max().item(), 0.25)
            self.assertTrue(torch.equal(decoded.logits.argmax(-1), expected_decode.argmax(-1)))


if __name__ == "__main__":
    unittest.main()
