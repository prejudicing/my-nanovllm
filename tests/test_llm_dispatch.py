import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import torch
from safetensors.torch import save_file
from nanovllm import LLM, SamplingParams
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from test_qwen35_distributed import tp_config


def write_checkpoint(path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(6)
    model = Qwen35ForCausalLM(tp_config()).eval()
    (path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "text_config": vars(tp_config())})
    )
    save_file(
        {
            name: parameter.detach().contiguous()
            for name, parameter in model.named_parameters()
        },
        path / "model.safetensors",
    )
    tokenizer = Tokenizer(WordLevel({f"t{i}": i for i in range(128)}, unk_token="t0"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="t0", eos_token="t127"
    ).save_pretrained(path)


class PublicEntryTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要两张GPU验证NCCL")
    def test_public_two_gpu_nccl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_checkpoint(path)
            options = dict(
                device="cuda",
                dtype="float32",
                max_model_len=64,
                max_num_seqs=2,
                greedy=True,
            )
            with LLM(path, **options) as full:
                expected = full.generate([[1, 2, 3], [4]], SamplingParams(max_tokens=2))
            with LLM(
                path, tensor_parallel_size=2, distributed_backend="nccl", **options
            ) as parallel:
                actual = parallel.generate(
                    [[1, 2, 3], [4]], SamplingParams(max_tokens=2)
                )
                self.assertEqual(
                    [r["token_ids"] for r in actual], [r["token_ids"] for r in expected]
                )

    def _check_tp_recovery(self, device, backend):
        from nanovllm.engine.qwen35_engine import Qwen35Engine
        from scripts.verify_qwen35_tp import check_recovery

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_checkpoint(path)
            engine = Qwen35Engine.from_pretrained(
                path,
                device=device,
                dtype=torch.float32,
                greedy=True,
                tensor_parallel_size=2,
                distributed_backend=backend,
                max_requests=1,
                max_num_batched_tokens=6,
                use_paged_kv=True,
                compression=dict(keep=8, recent=4, interval=4),
            )
            try:
                check_recovery(engine, list(range(1, 18)))
            finally:
                engine.close()

    def test_gloo_compression_recovery(self):
        self._check_tp_recovery("cpu", "gloo")

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "需要两张GPU验证NCCL")
    def test_nccl_compression_recovery(self):
        self._check_tp_recovery("cuda", "nccl")

    def test_qwen35_generate_continuous_step_and_context_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_checkpoint(path)
            with LLM(
                path,
                device="cpu",
                dtype="float32",
                max_model_len=64,
                max_num_seqs=2,
                greedy=True,
            ) as llm:
                outputs = llm.generate(
                    [[1, 2, 3], [4]], SamplingParams(max_tokens=2), use_tqdm=False
                )
                self.assertEqual([len(o["token_ids"]) for o in outputs], [2, 2])
                seq_id = llm.add_request([1, 2], SamplingParams(max_tokens=1))
                outputs, count = llm.step()
                self.assertEqual(outputs[0][0], seq_id)
                self.assertTrue(llm.is_finished())
                self.assertTrue(llm.cache_stats()["batching"])
            self.assertEqual(llm.cache_stats()["allocated_linear_pool_bytes"], 0)
            llm.exit()

    def test_qwen35_public_two_rank_gloo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_checkpoint(path)
            options = dict(
                device="cpu",
                dtype="float32",
                max_model_len=64,
                max_num_seqs=2,
                greedy=True,
            )
            with LLM(path, **options) as full:
                expected = full.generate([[1, 2, 3], [4]], SamplingParams(max_tokens=2))
            with LLM(
                path,
                tensor_parallel_size=2,
                distributed_backend="gloo",
                distributed_timeout=30,
                **options,
            ) as tp:
                actual = tp.generate([[1, 2, 3], [4]], SamplingParams(max_tokens=2))
                self.assertEqual(
                    [r["token_ids"] for r in actual], [r["token_ids"] for r in expected]
                )
                self.assertEqual(tp.cache_stats()["tensor_parallel_size"], 2)

    def test_original_qwen3_route_and_arguments_remain_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
            engine = Mock()
            engine.generate.return_value = [{"text": "ok", "token_ids": [1]}]
            with patch(
                "nanovllm.engine.llm_engine.LLMEngine", return_value=engine
            ) as factory:
                llm = LLM(tmp, enforce_eager=True, tensor_parallel_size=1)
                factory.assert_called_once_with(
                    tmp, enforce_eager=True, tensor_parallel_size=1
                )
                self.assertEqual(
                    llm.generate(
                        ["hello"], SamplingParams(max_tokens=1), use_tqdm=False
                    )[0]["text"],
                    "ok",
                )
                llm.close()
                llm.close()
                engine.exit.assert_called_once()

    def test_messages_use_multimodal_engine_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5", "vision_config": {}})
            )
            engine = Mock()
            engine.prepare_messages.return_value = "prepared"
            with patch(
                "nanovllm.engine.qwen35_engine.Qwen35Engine.from_pretrained",
                return_value=engine,
            ):
                llm = LLM(tmp)
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": "example.png"}],
                    }
                ]
                sp = SamplingParams(max_tokens=1)
                llm.generate(messages, sp)
                engine.prepare_messages.assert_called_once_with(messages, sp)
                engine.generate.assert_called_once_with(["prepared"], [sp])
                llm.add_request(messages, sp)
                engine.add_multimodal_request.assert_called_once_with(messages, sp)
                llm.close()


if __name__ == "__main__":
    unittest.main()
