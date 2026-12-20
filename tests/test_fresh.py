import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import mlx.core as mx
import numpy as np

from macfit import Client, PairRanker
from macfit.inkling import bf16_table, selected_rows
from macfit.client import binary_weights


class FreshTests(unittest.TestCase):
    def test_normal_equations_and_margin(self):
        rng = np.random.default_rng(231)
        for n, h in [(4, 12), (19, 5), (8, 8)]:
            x = rng.normal(size=(n, h)).astype("f")
            x[-1] = x[0]
            y = rng.integers(2, size=n)
            w = rng.normal(size=(2, h)).astype("f")
            alpha = 0.01
            lam = alpha * (x.astype(float) ** 2).sum() / n
            a = np.vstack([x, np.sqrt(lam) * np.eye(h)])
            b = np.r_[1.0 - 2 * y, np.zeros(h)]
            ref = np.linalg.lstsq(a, b, rcond=None)[0]
            np.testing.assert_allclose(binary_weights(x, y, alpha), ref, atol=1e-11)
            c = Client.from_features(w, rank=1)
            job = c.prepare("sft", x, y)
            job.step()
            c.fit_binary(x, y, ridge=alpha)
            with self.assertRaises(RuntimeError):
                job.step()
            self.assertEqual(c.trainer.steps, 0)
            for moments in (c.trainer.m, c.trainer.v):
                for v in moments.values():
                    np.testing.assert_array_equal(np.array(v), 0)
            p = c.trainer.p
            full = w.T + np.array(p["A"] @ p["B"])
            np.testing.assert_allclose(full[:, 0] - full[:, 1], ref, atol=5e-7)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "binary.safetensors"
                c.save(path)
                other = Client.from_features(w, rank=1).load(path)
                np.testing.assert_array_equal(
                    c.probabilities(x), other.probabilities(x)
                )

    def test_invalid_ridge(self):
        c = Client.from_features(np.eye(2))
        for bad in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                c.fit_binary(np.eye(2), [0, 1], ridge=bad)
        self.assertIsNone(c.trainer)
        with self.assertRaises(ValueError):
            c.fit_binary(np.zeros((2, 2)), [0, 1])

    def test_combined_isolation(self):
        rng = np.random.default_rng(89)
        x = rng.normal(size=(12, 11)).astype("f")
        y = rng.integers(2, size=7)
        w = rng.normal(size=(2, 11)).astype("f")
        a, b = Client.from_features(w), Client.from_features(w)
        a.encoder = Mock()
        a._features = Mock(return_value=x)
        result, p = a.sft_predict(["train"] * 7, y, ["held"] * 5, steps=17)
        a._features.assert_called_once()
        self.assertEqual(result, b.sft(x[:7], y, steps=17))
        np.testing.assert_array_equal(p, b.probabilities(x[7:]))
        for key in ("p", "m", "v"):
            for k in ("A", "B"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(a.trainer, key)[k]),
                    np.asarray(getattr(b.trainer, key)[k]),
                )

    def test_sparse_rows_and_pairs(self):
        from tokenizers import Tokenizer, models

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            key = "model.llm.embed.weight"
            table = mx.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.25]]).astype(mx.bfloat16)
            mx.save_safetensors(str(base / "tiny.safetensors"), {key: table})
            (base / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {key: "tiny.safetensors"}})
            )
            tok = Tokenizer(models.WordLevel({"a": 0, "b": 1, "c": 2}))
            tok.save(str(base / "tokenizer.json"))
            mapped = bf16_table(base, key)
            self.assertFalse(mapped.flags.writeable)
            np.testing.assert_array_equal(
                selected_rows(mapped, [2, 0, 2, 1]),
                np.array(table.astype(mx.float32))[[2, 0, 2, 1]],
            )
            c = PairRanker(base)
            rows = [("a", "b"), ("b", "a"), ("c", "c")]
            c.fit(rows, [0, 1, 1])
            m = c.margins(rows)
            self.assertGreater(m[0], 0)
            self.assertEqual(m[0], -m[1])
            self.assertEqual(m[2], 0)
            with tempfile.TemporaryDirectory() as output:
                path = Path(output) / "pairs.safetensors"
                c.save(path)
                np.testing.assert_array_equal(
                    PairRanker(base).load(path).margins(rows), m
                )
            with self.assertRaises(ValueError):
                c.fit(rows, [1, 0, 3])
            (base / "tiny.safetensors").write_bytes(b"short")
            with self.assertRaises(ValueError):
                bf16_table(base, key)
