"""Small synthetic residual stacks. No encoder or downloaded checkpoint needed."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import mlx.core as mx
import numpy as np

from macfit import Client
from macfit.inkling_train import ResidualAdapter


class ResidualTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = base = Path(directory.name)
        cfg = dict(
            attn_res_normalize_values=True,
            rms_norm_eps=1e-6,
            num_hidden_layers=24,
            n_layers_per_attn_res_block=6,
        )
        (base / "config.json").write_text(json.dumps(dict(text_config=cfg)))
        rng = np.random.default_rng(100)
        vectors = {
            "model.llm.attn_res.output_query": mx.array(
                rng.normal(size=16).astype("f")
            ),
            "model.llm.norm.weight": mx.ones(16, dtype=mx.bfloat16),
        }
        (base / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "test.safetensors" for k in vectors}})
        )
        mx.save_safetensors(str(base / "test.safetensors"), vectors)
        self.x = rng.normal(size=(12, 5, 16)).astype("f")
        self.y = np.arange(12) % 2
        self.client = Client.from_features(rng.normal(size=(2, 16)) / 4, lr=0.02)
        self.client.encoder = SimpleNamespace(base=base)
        self.adapter = ResidualAdapter(self.client)

    def test_residual_forward_and_gradients(self):
        model = self.adapter
        keys = model._keys(self.x)
        cotangent = np.random.default_rng(1).normal(size=(12, 16)).astype("f")

        def hidden(q, gain):
            def rms(x):
                return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)

            k = rms(self.x.astype(float))
            w = np.exp(k @ q / np.sqrt(16))
            return rms(np.einsum("nb,nbh->nh", w / w.sum(1, keepdims=True), k)) * gain

        q, g = [
            np.asarray(model.params[name]).astype(float) for name in ("query", "gain")
        ]
        np.testing.assert_allclose(
            model._hidden(model.params, keys), hidden(q, g), atol=2e-6
        )
        # Check smooth attention and normalization before BF16 rounding.
        grad = mx.grad(lambda p: (model._hidden(p, keys) * mx.array(cotangent)).sum())(
            model.params
        )
        for name in ("query", "gain"):
            expected = []
            for d in np.eye(16) * 1e-5:

                def value(t):
                    return (
                        hidden(q + t * d, g)
                        if name == "query"
                        else hidden(q, g + t * d)
                    ) * cotangent

                expected.append((value(1) - value(-1)).sum() / 2e-5)
            np.testing.assert_allclose(grad[name], expected, atol=5e-6)

    def test_both_vectors_train_and_resume(self):
        a = self.adapter
        before = a.probabilities(self.x)
        stats = a.sft(self.x, self.y, steps=12)
        self.assertLess(stats["final_loss"], stats["first_batch_loss"])
        self.assertFalse(np.array_equal(a.probabilities(self.x), before))
        head = Client.from_features(np.array(self.client.head.w))
        np.testing.assert_allclose(
            head.probabilities(a.hidden(self.x)), a.probabilities(self.x), atol=1e-6
        )
        for k in ("query", "gain"):
            self.assertFalse(np.array_equal(a.params[k], a.trainer.p[k]))
        path = self.base / "adapter.safetensors"
        a.save(path)
        b = ResidualAdapter(self.client).load(path)
        for model in (a, b):
            model.sft(self.x, self.y, steps=3)
        np.testing.assert_array_equal(a.probabilities(self.x), b.probabilities(self.x))
        results = a.rl(self.x, np.eye(2)[self.y], steps=8)
        self.assertEqual(results["steps"], 8)
        self.assertLess(results["final_loss"], results["first_batch_loss"])
        self.assertIsNone(self.client.trainer)

    def test_fused_policy_gradient(self):
        ref = self.adapter
        fast = ResidualAdapter(self.client, fused_rl=True)
        rewards = np.random.default_rng(2).normal(size=(12, 2)).astype("f")
        keys = ref._keys(self.x)
        for _ in range(6):
            p = ref.params if ref.trainer is None else ref.trainer.p

            def derivative(model):
                return mx.grad(
                    lambda q: model.objective("rl", q, keys, mx.array(rewards))
                )(p)

            a, b = derivative(ref), derivative(fast)
            for k in a:
                np.testing.assert_allclose(a[k], b[k], atol=1e-6)
            left = ref.rl(self.x, rewards, batch_size=5)
            right = fast.rl(self.x, rewards, batch_size=5)
            self.assertAlmostEqual(left["final_loss"], right["final_loss"], delta=2e-6)
            for field in ("p", "m", "v"):
                for k in a:
                    np.testing.assert_allclose(
                        getattr(ref.trainer, field)[k],
                        getattr(fast.trainer, field)[k],
                        atol=2e-6,
                    )

    def test_reject_malformed_states(self):
        for x in (self.x[:, :4], self.x[:, 0], self.x * np.nan, self.x[:0]):
            with self.assertRaises(ValueError):
                self.adapter.probabilities(x)
