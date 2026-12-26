from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from nanovllm.engine.qwen35_compression import Compression
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.qwen35_mtp import DraftHead, speculate
from nanovllm.engine.qwen35_tp import shard_model
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.models.qwen35_fp8 import load_fp8
from nanovllm.layers.qwen35_paged_kv import Qwen35KVDelta
from nanovllm.sampling_params import SamplingParams
from test_qwen35_distributed import tp_config
from test_qwen35_engine import independent_greedy


class Extensions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.cfg = tp_config()

    def test_rank_per_kv_head_and_recent(self):
        k = torch.tensor([[[[1.0], [5.0], [3.0], [0.0]], [[8.0], [2.0], [3.0], [0.0]]]])
        v = torch.arange(4).view(1, 1, 4, 1).expand_as(k)
        pair = Qwen35KVDelta(None, k, v, torch.ones(4, 1))
        _, selected = Compression(2, 1, 2, 1).select([pair])[0]
        self.assertEqual(selected.flatten().tolist(), [1, 3, 0, 3])

    def test_compact_failure_preemption_and_replay(self):
        cfg = self.cfg
        cfg.max_position_embeddings = 1024
        e = Qwen35Engine(
            Qwen35ForCausalLM(cfg),
            greedy=True,
            use_paged_kv=True,
            max_requests=2,
            max_num_batched_tokens=256,
            compression=dict(keep=128, recent=32, interval=256),
        )
        sp = SamplingParams(max_tokens=4, ignore_eos=True)
        seq = e.add_request([42] * 510, sp)
        e.step()
        pool = e.executor.states.kv_pool
        old = e.executor.states.get(seq)
        before = old.layers[1].read()
        with patch.object(pool, "_write_suffix", side_effect=RuntimeError("abort")):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                e.step()
        self.assertEqual(pool.num_used_blocks, 1)
        meter = e.executor.states.meter
        self.assertEqual((meter.count, meter.removed), (0, 0))
        torch.testing.assert_close(old.layers[1].read(), before)
        e.step()
        s = e.executor.states.get(seq)
        self.assertEqual((s.num_tokens, s.kv_length), (384, 128))
        self.assertEqual((meter.count, meter.removed), (1, 256))
        with self.assertRaises(ValueError):
            old.layers[1].read()
        e.step()
        self.assertTrue(e.preempt(seq))
        while not e.is_finished():
            e.step()
        self.assertEqual(pool.num_used_blocks, 0)
        self.assertEqual(
            e.result(seq)["token_ids"], e.generate([[42] * 510], sp)[0]["token_ids"]
        )
        e.close()

    def test_fp8_two_local_shards(self):
        c = self.cfg
        ref = Qwen35ForCausalLM(c)
        tensors = {}
        for name, p in ref.named_parameters():
            if p.ndim == 2 and "embed_tokens" not in name:
                t = (p.detach() * 10).to(torch.float8_e4m3fn)
                m, n = t.shape
                scale = torch.rand((m + 6) // 7, (n + 8) // 9)
                tensors[name] = t
                tensors[name + "_scale_inv"] = scale
                p.data.copy_(
                    t.float()
                    * scale.repeat_interleave(7, 0).repeat_interleave(9, 1)[:m, :n]
                )
            else:
                tensors[name] = p.detach()
        with TemporaryDirectory() as path:
            path = Path(path)
            (path / "config.json").write_text(
                json.dumps(
                    dict(
                        quantization_config=dict(
                            quant_method="fp8", weight_block_size=[7, 9]
                        )
                    )
                )
            )
            save_file(
                {k: v for k, v in tensors.items() if k.endswith("_inv")},
                path / "scales.safetensors",
            )
            save_file(
                {k: v for k, v in tensors.items() if not k.endswith("_inv")},
                path / "model.safetensors",
            )
            for rank in range(2):
                actual = shard_model(Qwen35ForCausalLM(c), rank, 2)
                expected = shard_model(deepcopy(ref), rank, 2)
                self.assertGreater(load_fp8(actual, path)["fp8"], 0)
                torch.testing.assert_close(actual.state_dict(), expected.state_dict())

    def test_public_fp8_tp_compression(self):
        from test_llm_dispatch import write_checkpoint
        from safetensors.torch import load_file
        from nanovllm import LLM

        with TemporaryDirectory() as directory:
            path = Path(directory)
            write_checkpoint(path)
            raw = json.loads((path / "config.json").read_text())
            raw["quantization_config"] = dict(
                quant_method="fp8", weight_block_size=[8, 8]
            )
            (path / "config.json").write_text(json.dumps(raw))
            weights = load_file(path / "model.safetensors")
            name = "model.layers.1.self_attn.q_proj.weight"
            weights[name] = (weights[name] * 16).to(torch.float8_e4m3fn)
            weights[name + "_scale_inv"] = torch.full((16, 4), 1 / 16)
            save_file(
                {k: v.clone() for k, v in weights.items()}, path / "model.safetensors"
            )
            opts = dict(
                device="cpu",
                dtype="float32",
                greedy=True,
                max_model_len=64,
                max_num_seqs=2,
                compression=dict(keep=4, recent=2, interval=4),
                max_num_batched_tokens=5,
            )
            prompts = [[1, 3, 5, 2, 9] * 3, [6, 7, 8, 9] * 3]
            sp = SamplingParams(max_tokens=5, ignore_eos=True)
            with LLM(path, **opts) as full:
                expected = full.generate(prompts, sp)
            with LLM(
                path, tensor_parallel_size=2, distributed_backend="gloo", **opts
            ) as tp:
                actual = tp.generate(prompts, sp)
                self.assertGreater(tp.cache_stats()["compressions"], 2)
                self.assertEqual(
                    [r["token_ids"] for r in actual], [r["token_ids"] for r in expected]
                )

    def test_mtp_rejection_restores_target(self):
        m = Qwen35ForCausalLM(self.cfg).eval()
        draft = DraftHead(self.cfg, "cpu", torch.float32)
        prompt = [2, 8, 9, 4]
        expected = independent_greedy(m, prompt, 9)
        with torch.no_grad():
            draft.norm.weight.fill_(-1)
        out = speculate(m, draft, prompt, 9)
        self.assertGreater(out["rejected"], 0)
        self.assertEqual(out["token_ids"], expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_graph_slot_reuse_and_dynamic_tables(self):
        m = Qwen35ForCausalLM(self.cfg, device="cuda", dtype=torch.float16)

        def run(graph, backend="reference"):
            e = Qwen35Engine(
                deepcopy(m),
                max_requests=2,
                use_paged_kv=True,
                greedy=True,
                attention_backend="flash",
                cuda_graph=graph,
                compression=dict(keep=4, interval=4, recent=2, backend=backend),
            )
            sp = SamplingParams(max_tokens=7, ignore_eos=True)
            ids = [e.add_request(p, sp) for p in [[1, 2, 3, 4, 5, 6], [5, 2, 7, 1, 3]]]
            e.step()
            e.step()
            e.preempt(ids[0])
            while not e.is_finished():
                e.step()
            if graph:
                self.assertGreater(e.cache_stats()["graph_replays"], 1)
            e.close()
            return [e.result(i)["token_ids"] for i in ids]

        expected = run(False)
        self.assertEqual(expected, run(True))
        self.assertEqual(expected, run(True, "triton"))
