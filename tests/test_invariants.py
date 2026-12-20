"""Regression tests for reuse, optimizer boundaries and rejected inputs."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from macfit import Client
from macfit.train import atomic


class Invariants(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(472)
        self.w = rng.normal(size=(3, 17)).astype("f")
        self.x = rng.normal(size=(8, 17)).astype("f")
        self.y = rng.normal(size=(8, 3)).astype("f")

    def client(self):
        return Client.from_features(self.w, rank=2)

    def same(self, a, b):
        self.assertEqual(a.trainer.steps, b.trainer.steps)
        for k in ("p", "m", "v"):
            for name in ("A", "B"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(a.trainer, k)[name]),
                    np.asarray(getattr(b.trainer, k)[name]),
                )

    def test_mutations_and_interleaving(self):
        a, b = self.client(), self.client()
        x, y = self.x.copy(), self.y.copy()
        fixed = a.prepare("rl", x, y)
        for i in range(5):
            if i == 2:
                x[0] *= -1
            if i == 3:
                y[1] *= -1
            a.rl(x, y)
            b.prepare("rl", x.copy(), y.copy()).step()
            self.same(a, b)
            fixed.step()
            b.prepare("rl", self.x, self.y).step()
            self.same(a, b)
        y[0, 0] = np.nan
        with self.assertRaises(ValueError):
            a.rl(x, y)
        self.same(a, b)

    def test_chunking_restart_and_stale_jobs(self):
        for mode, y in (("sft", self.y.argmax(1)), ("rl", self.y)):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "state.safetensors"
                a, b = self.client(), self.client()
                job = a.prepare(mode, self.x, y)
                result = job.step(257, checkpoint=path)
                other = b.prepare(mode, self.x, y)
                first = other.step()
                for _ in range(256):
                    last = other.step()
                self.assertEqual(first["first_batch_loss"], result["first_batch_loss"])
                self.assertEqual(last["final_loss"], result["final_loss"])
                self.same(a, b)
                job.step()
                a.load(path)
                self.same(a, b)
                with self.assertRaises(RuntimeError):
                    job.step()
                getattr(a, mode)(self.x, y)
                other.step()
                self.same(a, b)

    def test_bad_checkpoint_is_transactional(self):
        a, b = self.client(), self.client()
        job = a.prepare("rl", self.x, self.y)
        b.rl(self.x, self.y)
        job.step()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.safetensors"
            a.save(path)
            state, meta = mx.load(str(path), return_metadata=True)
            mx.eval(state)
            meta = json.loads(meta["macfit"])
            for key, value in (("p.A", np.nan), ("m.B", np.inf), ("v.A", -1)):
                atomic(
                    path, {**state, key: mx.full(state[key].shape, float(value))}, meta
                )
                with self.assertRaises(ValueError):
                    a.load(path)
            for bad in (-1, True, 1.5, 2**31):
                atomic(path, state, dict(meta, steps=bad))
                with self.assertRaises(ValueError):
                    a.load(path)
            job.step()
            b.rl(self.x, self.y)
            self.same(a, b)

    def test_ordered_selection_matches_dense_autodiff(self):
        from macfit.train import loss

        rng = np.random.default_rng(37)
        w = rng.normal(size=(19, 17)).astype("f") / 4
        cols = np.array([16, 2, 11])
        b = rng.normal(size=(2, 19)).astype("f") / 5
        for mode, y in (("sft", self.y.argmax(1)), ("rl", self.y)):
            client = Client.from_features(w[cols], rank=2, cap=3)
            job = client.prepare(mode, self.x, y)
            tr = client.trainer
            tr.p["B"] = mx.array(b[:, cols])

            def objective(a, full_b):
                dense = mx.array(self.x) @ (mx.array(w.T) + a @ full_b)
                logits = 3 * mx.tanh(dense / 3)
                return loss(logits[:, mx.array(cols)], mx.array(y), mode)

            value, (da, db) = mx.value_and_grad(objective, argnums=(0, 1))(
                tr.p["A"], mx.array(b)
            )
            result = job.step()
            self.assertAlmostEqual(result["first_batch_loss"], float(value), delta=2e-6)
            np.testing.assert_allclose(
                np.array(tr.m["A"]) * 10, np.array(da), atol=2e-6
            )
            np.testing.assert_allclose(
                np.array(tr.m["B"]) * 10, np.array(db)[:, cols], atol=2e-6
            )
            np.testing.assert_array_equal(np.delete(np.array(db), cols, axis=1), 0)

    def test_learnable_heldout_control(self):
        # A frozen linear teacher with a decision boundary representable by the head.
        for seed in (71, 72, 73):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=(1280, 8)).astype("f")
            y = (x @ rng.normal(size=8) > 0).astype(int)
            for mode in ("rl", "sft"):
                with self.subTest(mode=mode, seed=seed):
                    c = Client.from_features(np.zeros((2, 8), "f"), lr=0.01, seed=seed)
                    targets = y[:256] if mode == "sft" else np.eye(2)[y[:256]]
                    getattr(c, mode)(x[:256], targets, steps=128)
                    predicted = c.probabilities(x[256:]).argmax(1)
                    self.assertGreater((predicted == y[256:]).mean(), 0.93)

    def test_large_uniform_batch(self):
        # All scores zero implies loss log(k), independent of the number of rows.
        for n, k in [(16384, 2), (16384, 7), (1024, 256)]:
            c = Client.from_features(np.zeros((k, 1), "f"))
            result = c.sft(np.zeros((n, 1), "f"), [0] * n)
            for name in ("first_batch_loss", "final_loss"):
                self.assertAlmostEqual(result[name], np.log(k), delta=5e-7)

    def test_native_to_minibatch_and_back(self):
        a, b = self.client(), self.client()
        for c in (a, b):
            c.rl(self.x, self.y, steps=10)
        # Explicitly materialize the reference state between backend changes.
        mx.eval(b.trainer.p, b.trainer.m, b.trainer.v)
        for c in (a, b):
            c.rl(self.x, self.y, steps=3, batch_size=3)
            c.rl(self.x, self.y, steps=10)
        self.same(a, b)

    def test_rejected_updates(self):
        for cap in (np.nan, np.inf, 0, -1, 1e-60):
            with self.assertRaises(ValueError):
                Client.from_features(self.w, cap=cap)
        a = self.client()
        job = a.prepare("rl", self.x, self.y)
        for steps in (0, True, -1, 1.1, 2**31):
            with self.assertRaises(ValueError):
                job.step(steps)
        with self.assertRaises(ValueError):
            a.rl(self.x, np.full_like(self.y, 1e100, dtype=float))
        self.assertEqual(a.trainer.steps, 0)
        old = np.array(a.trainer.p["A"])
        a.trainer.m["A"] = mx.full(old.shape, float("inf"))
        with self.assertRaises(FloatingPointError):
            job.step()
        np.testing.assert_array_equal(old, np.array(a.trainer.p["A"]))
        self.assertEqual(a.trainer.steps, 0)

    @unittest.skipUnless(shutil.which("z3"), "Z3 not installed")
    def test_algebra(self):
        path = Path(__file__).resolve().parents[1] / "proofs/updates.smt2"
        output = subprocess.check_output(["z3", str(path)], text=True, timeout=15)
        self.assertEqual(output.split(), ["unsat"] * 12)
