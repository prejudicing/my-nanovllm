import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


TOOL = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/inspect_qwen35_weights.py"))
inspect_header = TOOL["inspect_header"]
read_range = TOOL["read_range"]


class Response:
    def __init__(self, status, content_range, data):
        self.status = status
        self.headers = {"Content-Range": content_range}
        self.data = data
        self.read_called = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, size):
        self.read_called = True
        return self.data[:size]


class WeightHeaderTests(unittest.TestCase):
    def test_matrix_and_scalar(self):
        header = {
            "__metadata__": {"format": "pt"},
            "matrix": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
            "scalar": {"dtype": "F32", "shape": [], "data_offsets": [12, 16]},
        }
        result = inspect_header(json.loads(json.dumps(header)), "part.safetensors")
        self.assertEqual([(t["numel"], t["bytes"]) for t in result], [(6, 12), (1, 4)])

    def test_invalid_offsets(self):
        with self.assertRaises(ValueError):
            inspect_header({"w": {"dtype": "BF16", "shape": [1], "data_offsets": [5, 2]}}, "x")

    def test_range_read(self):
        response = Response(206, "bytes 8-11/100", b"abcd")
        with patch.dict(read_range.__globals__, urlopen=lambda *a, **kw: response):
            self.assertEqual(read_range("https://example.com/w", 8, 11), b"abcd")

    def test_full_download_refused_before_read(self):
        response = Response(200, "", b"entire model")
        with patch.dict(read_range.__globals__, urlopen=lambda *a, **kw: response):
            with self.assertRaises(ValueError):
                read_range("https://example.com/w", 0, 7)
        self.assertFalse(response.read_called)

    def test_wrong_range_or_truncated_response(self):
        for content_range, data in [("bytes 0-3/100", b"abcd"), ("bytes 8-11/100", b"ab")]:
            response = Response(206, content_range, data)
            with patch.dict(read_range.__globals__, urlopen=lambda *a, **kw: response):
                with self.assertRaises(ValueError):
                    read_range("https://example.com/w", 8, 11)


if __name__ == "__main__":
    unittest.main()
