"""Exercise warm text reuse without requiring a checkpoint."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from macfit import Client
from macfit.inkling import Encoder


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        self.client = Client.from_features(np.eye(2))
        self.client.tok = Mock()
        self.client.tok.encode.side_effect = lambda p, **kw: SimpleNamespace(
            ids=list(map(ord, p))
        )
        self.client.encoder = Mock()
        self.client.encoder.encode.side_effect = lambda requests: [
            np.array([[ids[0], pos[0]]], dtype="f") for ids, pos in requests
        ]

    def test_prompt_and_result_mutations(self):
        prompts = ["x", "yy", "x"]
        first = self.client.features(prompts)
        expected = first.copy()
        first[:] = -1
        second = self.client.features(iter(prompts))
        np.testing.assert_array_equal(second, expected)
        second[:] = 0
        np.testing.assert_array_equal(self.client.features(prompts), expected)
        self.assertEqual(self.client.tok.encode.call_count, 3)
        self.client.encoder.encode.assert_called_once()
        prompts[0], prompts[1] = prompts[1], prompts[0]
        np.testing.assert_array_equal(
            self.client.features(prompts), expected[[1, 0, 2]]
        )
        self.assertEqual(self.client.encoder.encode.call_count, 2)

    def test_oversize_bypass(self):
        with patch("macfit.client._FEATURE_CACHE_BYTES", 16):
            for _ in range(2):
                self.client.features(["x" * 50])
        self.assertEqual(self.client.encoder.encode.call_count, 2)

    def test_encoder_disk_hit_and_forced_refresh(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "config.json").write_text(
                '{"text_config": {"vocab_size": 10}}'
            )
            enc = object.__new__(Encoder)
            enc.base = enc.cache = base
            enc.limit = 1 << 20
            enc.hits = 0
            enc.batch_rows = 1
            x = np.ones((1, 2304), dtype="f")
            enc._stream = Mock(side_effect=[[x], [2 * x]])
            enc.features([1], [1])
            with patch.object(Path, "glob", side_effect=AssertionError):
                np.testing.assert_array_equal(enc.features([1], [1]), x)
                np.testing.assert_array_equal(
                    enc.features([1], [1], reuse=False), 2 * x
                )
                np.testing.assert_array_equal(enc.features([1], [1]), x)
            self.assertEqual(enc.hits, 2)
