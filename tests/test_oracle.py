"""Trajectory tests against float64 finite differences, independent of autodiff."""

import unittest

import mlx.core as mx
import numpy as np

from macfit import Client


def flatten(state):
    return np.concatenate([np.asarray(state[k]).ravel() for k in ("A", "B")]).astype(
        float
    )


class TrajectoryTests(unittest.TestCase):
    def trajectory(self, mode, n, h, c, rank, cap, scale, steps):
        rng = np.random.default_rng(978)
        w = rng.normal(0, h**-0.5, (c, h)).astype("f")
        x = rng.normal(size=(n, h)).astype("f")
        actions = rng.integers(c, size=n)
        rewards = (scale * rng.normal(size=(n, c))).astype("f")
        advantages = np.linspace(-1, 1, n, dtype="f")
        lr = 0.002
        client = Client.from_features(w, rank=rank, cap=cap, lr=lr)
        tr = client._trainer(mode)
        tr.p["B"] = mx.array(rng.normal(0, 0.2, (rank, c)).astype("f"))
        p = flatten(tr.p)
        m = np.zeros_like(p)
        v = np.zeros_like(p)
        if mode != "reinforce":
            job = client.prepare(mode, x, actions if mode == "sft" else rewards)

        def evaluate(params):
            # Batch all coordinate perturbations. Form the dense projection first.
            a = params[:, : h * rank].reshape(-1, h, rank)
            b = params[:, h * rank :].reshape(-1, rank, c)
            z = cap * np.tanh((x @ (w.T + a @ b)) / cap)
            logp = z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
            if mode == "rl":
                # Apply the baseline *after* computing uncentered expected return.
                loss = rewards.mean(dtype=float) - (np.exp(logp) * rewards).sum(
                    -1
                ).mean(-1)
            else:
                ce = -logp[:, np.arange(n), actions]
                loss = (ce * advantages if mode == "reinforce" else ce).mean(-1)
            return loss, np.exp(logp)

        delta = 1e-5
        shifts = np.eye(len(p)) * delta
        for t in range(1, steps + 1):
            before, _ = evaluate(p[None])
            g = (evaluate(p + shifts)[0] - evaluate(p - shifts)[0]) / (2 * delta)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g**2
            p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-6)
            after, prob = evaluate(p[None])
            if mode == "reinforce":
                stats = client.reinforce(x, actions, advantages)
            else:
                stats = job.step()
            self.assertEqual(stats["steps"], t)
            self.assertAlmostEqual(stats["first_batch_loss"], before[0], delta=3e-6)
            self.assertAlmostEqual(stats["final_loss"], after[0], delta=3e-6)
            np.testing.assert_allclose(flatten(tr.p), p, atol=3e-6, rtol=0)
            np.testing.assert_allclose(flatten(tr.m), m, atol=2e-6, rtol=2e-5)
            np.testing.assert_allclose(flatten(tr.v), v, atol=1e-8, rtol=4e-5)
            np.testing.assert_allclose(
                client.probabilities(x), prob[0], atol=3e-6, rtol=0
            )

    def test_prepared(self):
        for mode in ("sft", "rl"):
            for shape in [(1, 3, 2, 1), (7, 5, 4, 3)]:
                with self.subTest(mode=mode, shape=shape):
                    self.trajectory(mode, *shape, cap=1.5, scale=1, steps=32)

    def test_epsilon_matters(self):
        self.trajectory("rl", 5, 4, 3, 2, cap=30, scale=1e-5, steps=8)

    def test_reinforce_signed_advantages(self):
        self.trajectory("reinforce", 5, 4, 3, 2, cap=30, scale=1, steps=1)
