import unittest
import tempfile
from pathlib import Path

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.utils.qwen35_benchmark import distribution, summarize_trial, summarize_trials
from scripts.benchmark_qwen35 import make_prompts, measure_workload, memory_snapshot, write_summary
from test_qwen35_engine import tiny_config
import torch


def fixture():
    requests = [{'token_ids': [1, 2, 3], 'token_times_s': [1., 3., 5.]},
                {'token_ids': [4, 5, 6], 'token_times_s': [2., 4., 5.]}]
    steps = [dict(phase='prefill', duration_s=1., scheduled_tokens=4, emitted_tokens=1,
                  kv_used_blocks_after_run=1, active_state_slots_after_run=1),
             dict(phase='prefill', duration_s=1., scheduled_tokens=2, emitted_tokens=1,
                  kv_used_blocks_after_run=2, active_state_slots_after_run=2),
             dict(phase='decode', duration_s=1., scheduled_tokens=2, emitted_tokens=2,
                  kv_used_blocks_after_run=2, active_state_slots_after_run=2),
             dict(phase='decode', duration_s=2., scheduled_tokens=2, emitted_tokens=2,
                  kv_used_blocks_after_run=2, active_state_slots_after_run=2)]
    return requests, steps


class BenchmarkMetricsTests(unittest.TestCase):
    def test_ttft_tpot_and_rates_include_waiting_and_exclude_prefill_from_decode(self):
        requests, steps = fixture()
        result = summarize_trial(requests, steps, 5.)
        self.assertEqual(result['ttft_ms']['mean'], 1500)
        self.assertEqual(result['tpot_ms']['mean'], 1750)
        self.assertEqual(result['itl_ms']['mean'], 1750)
        self.assertEqual(result['output_tokens_per_s'], 1.2)
        self.assertEqual(result['prefill_processed_tokens_per_s'], 3.)
        self.assertAlmostEqual(result['decode_output_tokens_per_s'], 4 / 3)
        self.assertEqual(result['peak_kv_used_blocks'], 2)

    def test_one_output_token_has_no_tpot_or_decode_rate(self):
        requests = [{'token_ids': [1], 'token_times_s': [.25]}]
        steps = [dict(phase='prefill', duration_s=.25, scheduled_tokens=8, emitted_tokens=1,
                      kv_used_blocks_after_run=1, active_state_slots_after_run=1)]
        result = summarize_trial(requests, steps, .25)
        self.assertIsNone(result['tpot_ms']['mean'])
        self.assertIsNone(result['decode_output_tokens_per_s'])
        self.assertEqual(result['output_tokens_per_s'], 4)

    def test_percentiles_and_missing_data(self):
        self.assertEqual(distribution([10, 20])['p50'], 15)
        self.assertEqual(distribution([10, 20])['p95'], 19.5)
        self.assertIsNone(distribution([])['mean'])
        self.assertEqual(distribution([7])['p95'], 7)

    def test_rejects_invalid_timestamps(self):
        for times, tokens in (([], []), ([2, 1], [1, 2]), ([-1], [1]), ([6], [1]), ([1], [1, 2])):
            with self.assertRaises(ValueError):
                summarize_trial([{'token_times_s': times, 'token_ids': tokens}], [], 5.)

    def test_aggregate_uses_trials_as_samples_and_detects_token_differences(self):
        requests, steps = fixture()
        metrics = summarize_trial(requests, steps, 5.)
        memory = dict(peak_allocated_bytes=1000, peak_extra_allocated_bytes=100, peak_reserved_bytes=1200)
        trials = [dict(backend=b, repeat=i, requests=requests, metrics=metrics, memory=memory)
                  for i in range(2) for b in ('reference', 'flash')]
        trials[-1] = {**trials[-1], 'requests': [{'token_ids': [9], 'token_times_s': [1.]}]}
        result = summarize_trials(trials)
        self.assertEqual(result['backends']['reference']['output_tokens_per_s']['count'], 2)
        self.assertTrue(result['backends']['reference']['outputs_stable_across_trials'])
        self.assertFalse(result['backends']['flash']['outputs_stable_across_trials'])
        self.assertTrue(result['paired_comparisons'][0]['outputs_match'])
        self.assertFalse(result['paired_comparisons'][1]['outputs_match'])
        self.assertEqual(result['paired_comparisons'][0]['output_throughput_ratio_flash_over_reference'], 1)

    def test_markdown_summary_exposes_output_mismatch(self):
        requests, steps = fixture()
        metrics = summarize_trial(requests, steps, 5.)
        memory = dict(peak_allocated_bytes=1000, peak_extra_allocated_bytes=100, peak_reserved_bytes=1200)
        trials = [dict(backend=b, repeat=0, requests=requests, metrics=metrics, memory=memory)
                  for b in ('reference', 'flash')]
        trials[1]['requests'] = [{'token_ids': [9], 'token_times_s': [1.]}]
        with tempfile.TemporaryDirectory() as directory:
            write_summary(Path(directory), {'summary': summarize_trials(trials)})
            text = (Path(directory) / 'summary.md').read_text()
        self.assertIn('0/1', text)
        self.assertIn('存在生成token差异', text)

    def test_synthetic_workload_is_seeded_and_has_exact_lengths(self):
        prompts = make_prompts(128, [3, 5], 3, 17)
        self.assertEqual(list(map(len, prompts)), [3, 5, 3])
        self.assertEqual(prompts, make_prompts(128, [3, 5], 3, 17))
        self.assertNotEqual(prompts, make_prompts(128, [3, 5], 3, 18))
        self.assertTrue(all(0 <= t < 128 for p in prompts for t in p))


class BenchmarkWorkloadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.engine = Qwen35Engine(Qwen35ForCausalLM(tiny_config()), max_requests=1, max_num_seqs=2,
                                   max_num_batched_tokens=2, use_paged_kv=True, greedy=True)

    def tearDown(self):
        self.engine.close()

    def test_chunked_prefill_and_slot_waiting_have_correct_token_counts(self):
        result = measure_workload(self.engine, [[1, 2, 3], [4, 5]], 3)
        self.assertEqual(result['metrics']['generated_tokens'], 6)
        self.assertEqual(sum(s['emitted_tokens'] for s in result['steps'] if s['phase'] == 'decode'), 4)
        self.assertEqual(sum(s['scheduled_tokens'] for s in result['steps'] if s['phase'] == 'prefill'), 5)
        self.assertEqual([len(r['token_times_s']) for r in result['requests']], [3, 3])
        self.assertGreater(result['requests'][1]['token_times_s'][0], result['requests'][0]['token_times_s'][-1])
        self.assertEqual(result['cache']['kv_used_blocks'], 0)
        self.assertEqual(result['metrics']['peak_active_state_slots'], 1)
        self.assertTrue(all(v is None for v in memory_snapshot(torch.device('cpu')).values()))

    def test_final_step_release_does_not_hide_peak_blocks(self):
        result = measure_workload(self.engine, [[1, 2]], 1)
        self.assertEqual(result['metrics']['peak_kv_used_blocks'], 1)
        self.assertEqual(self.engine.last_step['kv_used_blocks'], 0)
        self.assertEqual(result['metrics']['tpot_ms']['count'], 0)
        self.assertIsNone(result['metrics']['decode_output_tokens_per_s'])


if __name__ == '__main__':
    unittest.main()
