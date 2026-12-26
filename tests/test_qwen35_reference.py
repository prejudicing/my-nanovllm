"""在参考环境执行；只使用小规模随机模型，不下载权重。"""

from pathlib import Path
import runpy
import tempfile
import unittest

import torch
from safetensors.torch import save_file

try:
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
except ImportError:
    Qwen3_5ForCausalLM = None


@unittest.skipIf(Qwen3_5ForCausalLM is None, "请使用 .venv-qwen35-ref/bin/python")
class ReferenceModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.config = Qwen3_5TextConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=64,
            linear_num_key_heads=2, linear_num_value_heads=2,
            linear_key_head_dim=16, linear_value_head_dim=16,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                             "partial_rotary_factor": 1., "mrope_section": [3, 3, 2]},
            tie_word_embeddings=True,
        )
        self.config._attn_implementation = "eager"
        self.model = Qwen3_5ForCausalLM(self.config).eval()

    @torch.inference_mode()
    def test_tokenwise_matches_full_prefill(self):
        inputs = torch.tensor([[1, 2, 3, 4, 5]])
        whole = self.model(inputs, use_cache=False).logits[:, -1]
        cache = None
        for i in range(inputs.size(1)):
            result = self.model(inputs[:, i:i + 1], past_key_values=cache, use_cache=True)
            cache = result.past_key_values
        torch.testing.assert_close(result.logits[:, -1], whole, atol=1e-5, rtol=1e-4)

    def test_multimodal_checkpoint_prefix_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.config.save_pretrained(path)
            weights = {
                name.replace("model.", "model.language_model.", 1): value.contiguous()
                for name, value in self.model.state_dict().items() if name != "lm_head.weight"
            }
            save_file(weights, str(path / "model.safetensors"))
            loaded, info = Qwen3_5ForCausalLM.from_pretrained(
                path, config=self.config, attn_implementation="eager",
                key_mapping={r"^model\.language_model\.": "model."}, output_loading_info=True,
            )
            self.assertFalse(info["missing_keys"])
            self.assertFalse(info["unexpected_keys"])
            for name, value in self.model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], value, atol=0, rtol=0)
            self.assertEqual(loaded.lm_head.weight.data_ptr(), loaded.model.embed_tokens.weight.data_ptr())

    @torch.inference_mode()
    def test_cache_snapshot_survives_updates(self):
        tool = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/qwen35_reference.py"))
        output = self.model(torch.tensor([[1, 2, 3]]), use_cache=True)
        tensors = {}
        tool["snapshot_cache"](output.past_key_values, "prefill", tensors)
        key = "cache.prefill.conv_states.0"
        saved = tensors[key].clone()
        output.past_key_values.conv_states[0].zero_()
        torch.testing.assert_close(tensors[key], saved, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
