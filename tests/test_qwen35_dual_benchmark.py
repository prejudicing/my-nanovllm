import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import benchmark_qwen35_dual as dual


class DualBenchmarkTests(unittest.TestCase):
    def test_foreign_compute_invalidates_sample(self):
        gpu = ["0, 1, 0, 30, 25, 210", "1, 11, 0, 30, 25, 210"]
        apps = ["7, 00000000:01:00.0, 100"]
        with (
            TemporaryDirectory() as tmp,
            patch.object(dual, "query", side_effect=[gpu, [], gpu, apps, gpu, apps]),
            patch.object(dual.os, "getpgid", return_value=12),
        ):
            directory = Path(tmp)
            self.assertTrue(dual.sample(directory))
            self.assertTrue(dual.sample(directory, 12))
            self.assertFalse(dual.sample(directory, 23))
            rows = (directory / "check.jsonl").read_text().splitlines()
            self.assertEqual(json.loads(rows[-1])["foreign"], [7])

    def test_incomplete_or_leaking_trial_invalidates_report(self):
        trial = dict(
            requests=[dict(prompt_tokens=8192, token_ids=[1] * 16)] * 2,
            rank0_meter=dict(compressions=10),
            cache=dict(kv_used_blocks=0, active_slots=0),
        )
        report = dict(cache=dict(tensor_parallel_size=2), trials=[trial] * 10)
        dual.validate(report, 2, "triton")
        with self.assertRaises(ValueError):
            dual.validate(report, 2, "base")
        trial["cache"]["active_slots"] = 1
        with self.assertRaises(ValueError):
            dual.validate(report, 2, "triton")
        report["trials"].pop()
        with self.assertRaises(ValueError):
            dual.validate(report, 2, "triton")
