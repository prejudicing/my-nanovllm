from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.qwen35_tp import shard_model, validate_tp
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.sampling_params import SamplingParams
from test_qwen35_engine import tiny_config
from test_qwen35_multimodal import payload


def tp_config():
    cfg = tiny_config()
    cfg.num_key_value_heads = 2
    cfg.num_attention_heads = 4  # 覆盖Q头数多于KV头数的GQA分片。
    cfg.model_type = "qwen3_5_text"
    return cfg


def rank_check(rank, init_method, uneven=False):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    cfg = tp_config()
    if uneven:
        cfg.vocab_size = 129
        cfg.tie_word_embeddings = False
    model = Qwen35ForCausalLM(cfg).eval()
    local = shard_model(deepcopy(model), rank, 2)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        with torch.inference_mode():
            ids = torch.tensor([[1, 2, 3], [4, 0, 0]])
            full = model(ids, state=[None, None], batch_lengths=[3, 1])
            actual = local(ids, state=[None, None], batch_lengths=[3, 1])

            def compare_logits(actual_logits, expected):
                if rank == 0:
                    torch.testing.assert_close(
                        actual_logits, expected, atol=3e-5, rtol=1e-4
                    )
                else:
                    start = local.lm_head.start
                    valid = min(local.lm_head.local_size, cfg.vocab_size - start)
                    torch.testing.assert_close(
                        actual_logits[..., :valid],
                        expected[..., start : start + valid],
                        atol=3e-5,
                        rtol=1e-4,
                    )
                    if valid < local.lm_head.local_size:
                        assert actual_logits[..., valid:].isneginf().all()

            compare_logits(actual.logits, full.logits)
            for i in range(2):
                torch.testing.assert_close(
                    actual.states[i].layers[0].recurrent,
                    full.states[i].layers[0].recurrent[:, rank : rank + 1],
                    atol=3e-6,
                    rtol=1e-5,
                )
                torch.testing.assert_close(
                    actual.states[i].layers[1][0],
                    full.states[i].layers[1][0][:, rank : rank + 1],
                    atol=3e-6,
                    rtol=1e-5,
                )
            ids = full.logits.argmax(-1)[:, None]
            full_next = model(ids, state=full.states, batch_lengths=[1, 1])
            actual_next = local(ids, state=actual.states, batch_lengths=[1, 1])
            compare_logits(actual_next.logits, full_next.logits)
            assert local.cache_config.num_key_value_heads == 1
            assert local.model.layers[0].linear_attn.num_v_heads == 1
            assert (
                local.model.embed_tokens.weight is local.lm_head.weight
            ) == cfg.tie_word_embeddings
            assert local.model.embed_tokens.weight.shape[0] == (cfg.vocab_size + 1) // 2
    finally:
        dist.destroy_process_group()


class TensorParallelTests(unittest.TestCase):
    def test_uneven_untied_vocab_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                rank_check,
                args=((Path(directory) / "rendezvous").as_uri(), True),
                nprocs=2,
                join=True,
            )

    def test_two_real_gloo_ranks_match_full_model_and_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                rank_check,
                args=((Path(directory) / "rendezvous").as_uri(),),
                nprocs=2,
                join=True,
            )

    def test_rejects_unsupported_head_partition(self):
        with self.assertRaisesRegex(ValueError, "num_key_value_heads"):
            validate_tp(tiny_config(), 2)
        with self.assertRaises(ValueError):
            validate_tp(tp_config(), 3)

    def test_cpu_engine_dispatch_sampling_rollback_and_multimodal_payload(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        torch.manual_seed(5)
        model = Qwen35ForCausalLM(tp_config()).eval()
        serial = Qwen35Engine(
            model, use_paged_kv=True, greedy=True, max_requests=2, max_model_len=64
        )
        engine = None
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / "config.json").write_text(
                    json.dumps(
                        {"model_type": "qwen3_5", "text_config": vars(tp_config())}
                    )
                )
                save_file(
                    {
                        name: parameter.detach().contiguous()
                        for name, parameter in model.named_parameters()
                    },
                    path / "model.safetensors",
                )
                tokenizer = Tokenizer(
                    WordLevel({f"t{i}": i for i in range(128)}, unk_token="t0")
                )
                PreTrainedTokenizerFast(
                    tokenizer_object=tokenizer, unk_token="t0", eos_token="t127"
                ).save_pretrained(path)
                engine = Qwen35Engine.from_pretrained(
                    path,
                    device="cpu",
                    dtype=torch.float32,
                    tensor_parallel_size=2,
                    distributed_backend="gloo",
                    distributed_timeout=30,
                    use_paged_kv=True,
                    greedy=True,
                    max_requests=2,
                    max_model_len=64,
                    max_num_batched_tokens=2,
                )
                sp = SamplingParams(max_tokens=3, ignore_eos=True)
                expected = serial.generate([[1, 2, 3], [4]], sp)
                ids = [engine.add_request(p, sp) for p in ([1, 2, 3], [4])]
                engine.step()
                old = engine.executor.states.get(ids[0])
                engine.executor.greedy = False
                with patch(
                    "torch.multinomial", side_effect=RuntimeError("sampling failure")
                ):
                    with self.assertRaisesRegex(RuntimeError, "sampling failure"):
                        engine.step()
                self.assertIs(engine.executor.states.get(ids[0]), old)
                engine.executor.greedy = True
                with patch.object(
                    engine.executor.states.kv_pool,
                    "_write_suffix",
                    side_effect=RuntimeError("commit failure"),
                ):
                    with self.assertRaisesRegex(RuntimeError, "commit failure"):
                        engine.step()
                self.assertIs(engine.executor.states.get(ids[0]), old)
                while not engine.is_finished():
                    engine.step()
                self.assertEqual(
                    [engine.result(i)["token_ids"] for i in ids],
                    [r["token_ids"] for r in expected],
                )
                p = payload()
                expected_mm = serial.generate([p], sp)[0]["token_ids"]
                seq_id = engine.add_request(p, sp)
                engine.step()
                self.assertTrue(engine.preempt(seq_id))
                while not engine.is_finished():
                    engine.step()
                self.assertEqual(engine.result(seq_id)["token_ids"], expected_mm)
                cancelled = engine.add_request([6, 7], sp)
                engine.step()
                engine.cancel(cancelled)
                self.assertEqual(engine.cache_stats()["active_slots"], 0)
                processes = list(engine.executor.processes)
                engine.close()
                self.assertTrue(all(not process.is_alive() for process in processes))
                self.assertFalse(dist.is_initialized())
        finally:
            if engine is not None:
                engine.close()
            serial.close()


if __name__ == "__main__":
    unittest.main()
