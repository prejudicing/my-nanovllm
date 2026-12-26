import unittest

import torch

from nanovllm.engine.qwen35_compression import Compression
from nanovllm.layers.qwen35_packed_attention import _observe
from scripts.trace_qwen35_needle import Trace, locate, summarize


class SelectionTests(unittest.TestCase):
    def test_observe_respects_packed_request_boundary(self):
        q = torch.arange(5 * 4 * 2).reshape(5, 4, 2)
        policy = Compression(8, 4, 4, observation=4)
        torch.testing.assert_close(_observe(q, 3, 2, policy), q[3:].transpose(0, 1))
        torch.testing.assert_close(_observe(q, 3, 1, policy), q[3])
        self.assertIsNone(_observe(q, 0, 3, None))

    def test_causal_observation(self):
        # 第一个 Query 的最后一列来自未来，若不遮罩，它的投票会接近零。
        scores = torch.tensor(
            [[[[8.0, 0.0, 0.0, 0.0, 100.0], [0.0, 3.0, 0.0, 0.0, 0.0]]]]
        )
        policy = Compression(3, 2, 2, 1, observation=2)
        self.assertEqual(policy.best_indices(scores, 2).item(), 0)

    def test_shared_positions_stay_within_request_and_head(self):
        policy = Compression(3, 1, 2, 1, layer_selection="max")
        scores = torch.zeros(4, 2, 6, 6)
        for request in range(2):
            for head in range(2):
                first = 2 * (head ^ request)
                for layer in range(2):
                    scores[2 * request + layer, head, :, first + layer] = 10
        best = policy.best_indices(scores, num_layers=2)
        self.assertEqual(best.tolist(), [[[0, 1], [2, 3]]] * 2 + [[[2, 3], [0, 1]]] * 2)

    def test_prefix_is_in_budget(self):
        policy = Compression(4, 2, 2, 1, sink=1)
        scores = torch.arange(6.0).view(1, 1, 1, 6)
        self.assertEqual(policy.best_indices(scores).tolist(), [[[0, 3]]])
        for settings in (
            dict(sink=3),
            dict(sink=-1),
            dict(observation=3),
            dict(observation=0),
            dict(layer_selection="bad"),
        ):
            with self.assertRaises(ValueError):
                Compression(4, 2, 2, **settings)

    def test_trace_does_not_reintroduce_evicted_positions(self):
        trace = Trace([1, 4, 6])
        trace.record(torch.tensor([[[1, 3], [0, 2]]]), 5, 1)
        self.assertEqual(trace.events[0]["retained"], [[[1, 1, -1], [0, 1, -1]]])
        trace.record(torch.tensor([[[1, 2], [0, 2]]]), 5, 1)
        self.assertEqual(trace.events[1]["retained"], [[[0, 1, 1], [0, 1, 1]]])
        self.assertEqual(trace.seen, 7)
        self.assertEqual(locate([0, 1, 2, 3], [1, 2]), [1, 2])
        with self.assertRaises(ValueError):
            locate([1, 2, 1, 2], [1, 2])

    def test_summary_excludes_unseen_and_recent_positions(self):
        trace = Trace([1, 2])
        trace.record(torch.tensor([[[1], [0]]]), 4, 2)
        trace.record(torch.tensor([[[0], [1]]]), 5, 2)
        report = dict(
            policy=dict(recent=2),
            layers=[3],
            rows=[dict(positions=[1, 2], events=trace.events, score=1.0)],
        )
        stats = summarize(report)
        self.assertEqual(list(stats["events"]), ["6"])
        self.assertEqual(stats["events"]["6"], dict(heads_per_layer=2, intact={"3": 0}))

    def test_rank_gives_both_layers_their_first_choice(self):
        # 两层注意力的集中程度不同。平均排名只用于最佳名次相同时的排序。
        policy = Compression(3, 1, 2, 1, layer_selection="rank")
        scores = torch.tensor(
            [[[[9.0, 8.0, 0.0, 0.0, 0.0]]], [[[0.0, 0.0, 0.1, 0.0, 0.0]]]]
        )
        self.assertEqual(
            policy.best_indices(scores, num_layers=2).tolist(), [[[0, 2]], [[0, 2]]]
        )
