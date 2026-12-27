import unittest
from scripts.summarize_qwen35_compare import kv_mib, timing


class ComparisonTests(unittest.TestCase):
    def test_mixed_step(self):
        rows = [
            dict(token_times_s=t, token_ids=[1, 2, 3], prompt_tokens=8)
            for t in ([1, 2, 3], [2, 3, 4])
        ]
        stats = timing(dict(requests=rows, seconds=4))
        self.assertEqual(stats["ttft_ms"], 1500)
        self.assertEqual(stats["tpot_ms"], 1000)
        self.assertEqual(stats["input_until_last_ttft_tokens_per_s"], 8)
        self.assertEqual(stats["decode_tail_tokens_per_s"], 1.5)
        self.assertEqual(stats["output_tokens_per_s"], 1.5)

    def test_hybrid_pages(self):
        cfg = dict(
            groups=[
                dict(manager="MambaManager", page_bytes=2**20),
                dict(manager="FullAttentionManager", page_bytes=2**20),
            ]
        )
        self.assertEqual(kv_mib(dict(blocks=7, group_blocks=[2, 5]), cfg), 10)
        with self.assertRaises(ValueError):
            kv_mib(dict(blocks=6, group_blocks=[2, 5]), cfg)

    def test_custom_tp(self):
        cfg = dict(cache=dict(kv_block_bytes=4 * 2**20))
        self.assertEqual(kv_mib(dict(blocks=38), cfg), 304)

    def test_invalid_timing(self):
        for times in ([0, 1], [1, 1], [2, 3]):
            with self.assertRaises(ValueError):
                timing(
                    dict(
                        requests=[dict(token_times_s=times, token_ids=[0, 1])],
                        seconds=2,
                    )
                )

    def test_capacity_requires_shared_decode(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from scripts.compare_qwen35 import probe

        def run(prompts, tokens):
            return dict(
                requests=[
                    dict(token_times_s=[1] + list(range(2, 17))),
                    dict(token_times_s=[2] + list(range(3, 18))),
                ]
            )

        with TemporaryDirectory() as tmp:
            self.assertFalse(probe(Path(tmp), run, 2))
