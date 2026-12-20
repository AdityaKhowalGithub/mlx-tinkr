"""Stream tests with a tiny, deterministic recurrent MLX network."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from macfit.inkling import Encoder


class TinyLoop:
    loop = SimpleNamespace(core_start=1, core_end=7)
    layer_indices = [0] + list(range(1, 7)) * 3 + [7]

    def __init__(self, visits, widths):
        self.message_queries = mx.ones((6, 4, 2))
        self.layers = [self.layer(i, visits) for i in range(8)]
        self.widths = widths

    def embed(self, ids):
        self.widths.append(ids.shape)
        return mx.stack([ids, mx.ones_like(ids)], axis=-1).astype(mx.float32)

    @staticmethod
    def layer(index, visits):
        def forward(x, blocks, cache, msg):
            visits.append((index, forward, msg is not None))
            blocks.append(x)
            return x + index + (0 if msg is None else msg[..., 0, :])

        forward.parameters = lambda: {}
        return forward

    @staticmethod
    def final_input(blocks, x):
        return x[:, :, None, :]

    @staticmethod
    def norm(x):
        return x


class EncoderTests(unittest.TestCase):
    def stream(self, rows, batch_rows, active):
        visits, widths = [], []
        enc = object.__new__(Encoder)
        enc.base = None
        enc.batch_rows = batch_rows
        enc.load = Mock(
            side_effect=lambda: SimpleNamespace(model=TinyLoop(visits, widths))
        )
        with (
            patch("macfit.guard.check") as check,
            patch.object(mx, "set_cache_limit"),
            patch.object(mx, "get_active_memory", return_value=active),
        ):
            out = enc._stream(rows)
        self.assertEqual(check.call_count, 6)
        return out, visits, widths

    def test_batch_order_positions_and_tail(self):
        rows = [([i, 2, 3, 99], [1, 3] if i % 2 else [3]) for i in range(65)]
        rows.insert(3, ([8, 7], [1, 2]))
        rows.insert(8, ([9, 4], [2]))
        expected, _, _ = self.stream(rows, 1, 5 << 30)
        got, _, widths = self.stream(rows, 64, 0)
        self.assertEqual(widths, [(64, 3), (1, 3), (2, 2)])
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_retention_and_eviction(self):
        for active, count in [(0, 1), (5 << 30, 3)]:
            _, visits, _ = self.stream([([1], [1])], 1, active)
            self.assertEqual([i for i, _, _ in visits], TinyLoop.layer_indices)
            self.assertEqual(
                [m for _, _, m in visits], [False] * 7 + [True] * 12 + [False]
            )
            for i in range(1, 7):
                layers = {layer for j, layer, _ in visits if i == j}
                self.assertEqual(len(layers), count if i <= 4 else 3)

    def test_batch_limit(self):
        for value in [0, -1, 65, 1.25, True]:
            with self.assertRaises(ValueError):
                Encoder(batch_rows=value)

    def test_mapped_embedding_and_residual_cache(self):
        table = mx.array([[0, -1], [3.5, 2], [-0.25, 0.125]], dtype=mx.bfloat16)
        bits = np.array(table.view(mx.uint16))

        def load():
            net = TinyLoop([], [])
            net.embed_tokens = SimpleNamespace(weight=table)
            net.embed = Mock(side_effect=AssertionError("unexpected dense lookup"))
            net.embed_norm = lambda x: x * 2
            return SimpleNamespace(model=net)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("macfit.guard.check"),
            patch.object(mx, "set_cache_limit"),
            patch("macfit.inkling.bf16_table", return_value=bits),
        ):
            base = Path(directory)
            config = dict(
                vocab_size=3,
                hidden_size=2,
                num_hidden_layers=8,
                n_layers_per_attn_res_block=1,
            )
            (base / "config.json").write_text(json.dumps({"text_config": config}))
            enc = object.__new__(Encoder)
            enc.base = enc.cache = base
            enc.limit = 1 << 20
            enc.hits = 0
            enc.batch_rows = 2
            enc.load = Mock(side_effect=load)
            rows = [([1, 0, 2], [1, 3]), ([2, 1, 0], [3])]
            features = enc.encode(rows)
            stacks = enc.encode(rows, residuals=True)
            self.assertEqual(enc.hits, 0)
            np.testing.assert_array_equal(stacks[0][:, 0, :], [[7, 4], [-0.5, 0.25]])
            np.testing.assert_array_equal(stacks[1][:, 0, :], [[0, -2]])
            cached = enc.encode(rows, residuals=True)
            self.assertEqual(enc.hits, 2)
            for x, stack, repeat in zip(features, stacks, cached, strict=True):
                np.testing.assert_array_equal(x, stack[:, -1, :])
                np.testing.assert_array_equal(stack, repeat)
