import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from macfit import Client
from macfit.small import SmallBatch


class Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(721)
        self.w = rng.normal(size=(5, 48)).astype("f") / 10
        self.x = rng.normal(size=(22, 48)).astype("f")
        self.r = rng.uniform(-1, 1, (22, 5)).astype("f")
        self.y = self.r.argmax(1)

    def client(self):
        return Client.from_features(self.w, rank=3, seed=123, lr=0.003)

    def test_ffi_matches_mlx(self):
        for mode, y in [("sft", self.y), ("rl", self.r)]:
            a = self.client()
            b = self.client()
            tr = a._trainer(mode)
            batch = a.head.prepare(self.x, y, mode)
            fast = SmallBatch(tr, *batch)
            direct = b._trainer(mode)
            baseline = direct.evaluate(*batch)
            for val in fast.run(20):
                self.assertAlmostEqual(float(val), direct.step(*batch), places=4)
            self.assertLess(tr.evaluate(*batch), baseline)
            np.testing.assert_allclose(
                a.probabilities(self.x), b.probabilities(self.x), atol=2e-5
            )

    def test_resume(self):
        for size in [None, 6]:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "step.safetensors"
                a = self.client()
                a.rl(self.x, self.r, steps=11, batch_size=size)
                b = self.client()
                b.rl(self.x, self.r, steps=5, batch_size=size, checkpoint=path)
                c = self.client().load(path)
                c.rl(self.x, self.r, steps=6, batch_size=size)
                self.assertEqual(c.trainer.steps, 11)
                np.testing.assert_array_equal(
                    c.probabilities(self.x), a.probabilities(self.x)
                )
                with self.assertRaises(ValueError):
                    Client.from_features(self.w + 1).load(path)

    def test_switch_mode(self):
        c = self.client()
        c.sft(self.x, self.y, steps=5)
        p = c.probabilities(self.x)
        c.rl(self.x, np.zeros_like(self.r))
        np.testing.assert_array_equal(p, c.probabilities(self.x))

    def test_on_policy(self):
        c = self.client()
        choices = c.sample(self.x, seed=2)
        self.assertEqual(choices, c.sample(self.x, seed=2))
        c.reinforce(self.x, choices, np.ones(len(choices)))
        self.assertEqual(c.trainer.steps, 1)

    def test_reject_bad_data(self):
        c = self.client()
        for data in [self.r[:3], self.r * np.nan, self.r[:, :4]]:
            with self.assertRaises(ValueError):
                c.rl(self.x, data)
        with self.assertRaises(ValueError):
            c.sft(self.x, [6] * 22)
        with self.assertRaises(ValueError):
            c.rl(self.x, self.r, steps=0)

    def test_finite_difference(self):
        c = self.client()
        b = c.head.prepare(self.x, self.r, "rl")
        p = c.head.params

        def obj(p):
            return c.head.objective("rl", p, *b)

        g = mx.grad(obj)(p)
        e = mx.zeros_like(p["B"])
        e[0, 0] = 0.001
        actual = (obj(dict(p, B=p["B"] + e)) - obj(dict(p, B=p["B"] - e))) / 0.002
        self.assertAlmostEqual(float(g["B"][0, 0]), float(actual), places=4)


class PreparedTests(unittest.TestCase):
    def test_step_parity(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(12, 32)).astype("f")
        w = rng.normal(size=(3, 32)).astype("f")
        for mode, y in [
            ("rl", rng.normal(size=(12, 3))),
            ("sft", rng.integers(3, size=12)),
        ]:
            client = Client.from_features(w)
            ref = Client.from_features(w)
            job = client.prepare(mode, x, y)
            for _ in range(20):
                actual = job.step()
                expected = getattr(ref, mode)(x, y)
                self.assertAlmostEqual(
                    actual["final_loss"], expected["final_loss"], places=5
                )
            for key in ("p", "m", "v"):
                for k in ("A", "B"):
                    np.testing.assert_array_equal(
                        getattr(client.trainer, key)[k], getattr(ref.trainer, key)[k]
                    )
            if mode == "sft":
                client.rl(x, np.ones((12, 3)))
                with self.assertRaises(RuntimeError):
                    job.step()

    def test_board_chain_rule(self):
        from macfit.board import Board

        class Identity:
            def forward(self, p, x):
                return p

        op = object.__new__(Board)
        op.core = Identity()
        rng = np.random.default_rng(79)
        u, d, b = [mx.array(rng.normal(size=(9, 32)).astype("f")) for _ in range(3)]
        r, w = [mx.array(rng.normal(size=9).astype("f")) for _ in range(2)]
        v = 0.48 * (u - b)
        s = (v * d).sum(-1)
        p = mx.sigmoid(s)
        expected = (
            0.48 * ((-w * r * p * (1 - p) + 0.15 * s)[:, None] * d + 0.07 * v / 32) / 9
        )
        got = mx.grad(lambda q: op.objective("rl", q, None, d, r, w, b))(u)
        np.testing.assert_allclose(np.array(expected), np.array(got), atol=1e-6)
