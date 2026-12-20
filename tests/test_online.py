"""Compare grouped policy-gradient updates against one log probability per visit."""

from pathlib import Path
from runpy import run_path
import unittest
import numpy as np
import mlx.core as mx

HERE = Path(__file__).resolve().parents[1] / "examples"
distribution = run_path(str(HERE / "online_qwen.py"))["_distribution"]
Binary = run_path(str(HERE / "online_inkling.py"))["_Binary"]


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3275)
        self.idx = self.rng.integers(0, 8, 111)
        self.arm = self.rng.integers(0, 2, len(self.idx))
        self.advs = self.rng.uniform(-2, 2, len(self.idx)).astype("f")
        self.sums = np.zeros((8, 2), "f")
        np.add.at(self.sums, (self.idx, self.arm), self.advs / len(self.idx))

    def test_qwen_centered_mixture(self):
        x = self.rng.normal(size=(8, 2))
        b = self.rng.normal(size=(8, 2))

        def f(z):
            return -mx.sum(
                mx.array(self.sums) * mx.log(distribution(z, mx.array(b.astype("f"))))
            )

        loss, grad = mx.value_and_grad(f)(mx.array(x.astype("f")))
        expected = 0.0
        gradient = np.zeros_like(x)
        for i, a, w in zip(self.idx, self.arm, self.advs, strict=True):
            exp = np.exp((x[i] - b[i]) / 2)
            pi = exp / exp.sum()
            actual = 0.95 * pi[a] + 0.025
            expected -= w * np.log(actual) / len(self.idx)
            gradient[i] += (
                w * 0.95 * pi[a] / (2 * actual) * (pi - np.eye(2)[a]) / len(self.idx)
            )
        np.testing.assert_allclose(np.array(grad), gradient, atol=2e-7)
        self.assertAlmostEqual(float(loss), expected, places=6)
        neutral = mx.array(x.astype("f"))
        np.testing.assert_array_equal(
            np.array(distribution(neutral, neutral)), np.full_like(x, 0.5)
        )

    def test_inkling_grouped(self):
        from types import SimpleNamespace

        model = object.__new__(Binary)
        model.client = SimpleNamespace(
            head=SimpleNamespace(w=mx.array(self.rng.normal(size=(2, 32)).astype("f")))
        )
        model.eps = 1e-6
        p = {
            k: mx.array(self.rng.normal(size=32).astype("f")) for k in ["query", "gain"]
        }
        keys = mx.array(self.rng.normal(size=(8, 5, 32)).astype("f"))
        ref = model._hidden(p, keys)
        np.testing.assert_array_equal(
            np.array(model.logits(p, keys, ref)), np.zeros((8, 2))
        )
        p["gain"] = p["gain"] + 0.17

        def direct(t):
            z = model.logits(t, keys, ref)
            logp = z - mx.logsumexp(z, axis=1, keepdims=True)
            return -mx.mean(
                mx.array(self.advs)
                * logp[mx.array(self.idx.astype("i")), mx.array(self.arm.astype("i"))]
            )

        def grouped(t):
            return model.objective("reinforce", t, keys, ref, mx.array(self.sums))

        a, ga = mx.value_and_grad(direct)(p)
        b, gb = mx.value_and_grad(grouped)(p)
        self.assertAlmostEqual(float(a), float(b), places=6)
        for k in ga:
            np.testing.assert_allclose(np.array(ga[k]), np.array(gb[k]), atol=2e-7)
