import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from macfit.metal import metal_available, policy_loss_and_grad


class PolicyTests(unittest.TestCase):
    def check_oracle(self, x, y, cap):
        # Explicit float64 softmax Jacobian, without centering rewards for
        # the gradient. The baseline cancels because each Jacobian row sums to zero.
        raw, rewards = np.asarray(x).astype(float), np.asarray(y).astype(float)
        t = np.tanh(raw / cap)
        z = t * cap
        e = np.exp(z - z.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        jac = np.stack([np.diag(row) - np.outer(row, row) for row in p])
        expected = rewards.mean() - (p * rewards).sum(axis=1).mean()
        derivative = -np.einsum("bij,bi->bj", jac, rewards) * (1 - t * t) / len(t)
        for metal in (False, True):
            value, grad = policy_loss_and_grad(x, y, cap, metal=metal)
            self.assertAlmostEqual(float(value), expected, delta=1e-6)
            np.testing.assert_allclose(
                np.asarray(grad), derivative, atol=2e-7, rtol=2e-5
            )

    @unittest.skipUnless(metal_available(), "Requires Metal")
    def test_simd_rows(self):
        rng = np.random.default_rng(94)
        for n, k, cap in [(1, 2, 30.0), (7, 3, 1.0), (9, 17, 5.0), (129, 32, 30.0)]:
            with self.subTest(n=n, k=k):
                x, y = [
                    mx.array(rng.normal(size=(k, n)).astype("f")).T for _ in range(2)
                ]
                self.check_oracle(x, y, cap)
        self.check_oracle(
            mx.array([[1000.0, 1000.0, -1000.0]]), mx.array([[1.0, 5.0, 2.0]]), 30.0
        )
        self.check_oracle(mx.zeros((2, 5)), mx.ones((2, 5)), 1.0)

    def test_fallback(self):
        with patch("macfit.metal._kernel", side_effect=AssertionError):
            self.check_oracle(
                mx.ones((3, 33)),
                mx.arange(99, dtype=mx.float32).reshape(3, 33) / 100,
                1.0,
            )
            with patch("macfit.metal.metal_available", return_value=False):
                self.check_oracle(mx.ones((3, 2)), mx.zeros((3, 2)), 2.0)

    def test_reject_invalid(self):
        x = mx.ones((2, 2))
        for y in (x[0], x.astype(mx.float16), mx.ones((2, 3))):
            with self.assertRaises(ValueError):
                policy_loss_and_grad(x, y)
        for cap in (0.0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                policy_loss_and_grad(x, x, cap)
