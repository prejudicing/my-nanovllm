import unittest

import torch

from nanovllm.models.qwen35_fp8 import dequant


class FP8BlockTests(unittest.TestCase):
    def test_noncontiguous_rows_across_chunks_and_partial_columns(self):
        # Q/K/V 各取部分行，第二个分片的列也可能从 scale 块中间开始。
        shape = (769, 385)
        rows = torch.cat([torch.arange(257), torch.arange(512, 769)])
        scale = torch.arange(1, 29).reshape(7, 4).float() / 19
        full = (torch.arange(769 * 385).reshape(shape) % 41 - 20).float()
        full = full.to(torch.float8_e4m3fn).float()  # 对照也从量化后的数值开始。
        expected = (
            full * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:769, :385]
        )
        for cols in (
            torch.arange(128, 384),
            torch.arange(99, 355),
            torch.arange(192, 385),
        ):
            part = full[rows[:, None], cols].to(torch.float8_e4m3fn)
            actual = dequant(
                part, scale, rows, cols, shape, (128, 128), dtype=torch.bfloat16
            )
            torch.testing.assert_close(
                actual, expected[rows[:, None], cols].bfloat16(), atol=0, rtol=0
            )
