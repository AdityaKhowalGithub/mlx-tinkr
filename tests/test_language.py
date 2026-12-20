"""Tiny offline transformers, no downloaded weights required."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from macfit import TrainingClient, Datum


@unittest.skipUnless(
    importlib.util.find_spec("mlx_lm"), "install .[language]"
)
class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = [
            Datum([1, 2], [3, 4], [1.0, 0.25]),
            Datum([2, 4, 1, 3], [6], [2.0]),
        ]
        self.path = self.fixture("llama", False)

    def fixture(self, kind, tied):
        module = importlib.import_module(f"mlx_lm.models.{kind}")
        path = self.root / kind
        path.mkdir()
        config = dict(
            model_type=kind,
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            rms_norm_eps=1e-5,
            vocab_size=32,
            max_position_embeddings=128,
            tie_word_embeddings=tied,
        )
        (path / "config.json").write_text(json.dumps(config))
        tok = Tokenizer(models.WordLevel({str(i): i for i in range(32)}))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.save(str(path / "tokenizer.json"))
        mx.random.seed(42)
        model = module.Model(module.ModelArgs(**config))
        model.save_weights(str(path / "model.safetensors"))
        return path

    def test_menu_policy(self):
        from macfit import MenuPolicy

        prompts = ["1 2", "1 3 2"]

        def make(ps=prompts, **kwargs):
            return MenuPolicy(
                TrainingClient(self.path, choices=["3", "4", "5"]), ps, **kwargs
            )

        p = make()
        s = p.snapshot()
        np.testing.assert_allclose(s, np.ones((2, 3)) / 3)
        with self.assertRaises(ValueError):
            s[0, 0] = 0
        events = [(0, 2, 1.0), (0, 2, 0.5), (1, 0, -0.25)]
        for bad in [[], [(0, 3, 1)], [(0, 1, np.nan)]]:
            with self.assertRaises(ValueError):
                p.update(s, bad)
        with self.assertRaises(ValueError):
            p.update(s.copy(), events)
        stats = p.update(s, events)
        self.assertAlmostEqual(stats["loss"], 1.25 * np.log(3) / 3, places=6)
        self.assertGreater(p.snapshot()[0, 2], s[0, 2])
        with self.assertRaises(ValueError):
            p.update(s, events)
        path = self.root / "menu.safetensors"
        p.save(path)
        for wrong in [make(prompts[::-1]), make(temperature=1)]:
            with self.assertRaises(ValueError):
                wrong.load(path)
        restored = make()
        old = restored.snapshot()
        restored.load(path)
        np.testing.assert_array_equal(restored.snapshot(), p.snapshot())
        with self.assertRaises(ValueError):
            restored.update(old, events)

    def test_menu_gradient(self):
        for path in [self.path, self.fixture("qwen2", True)]:
            c = TrainingClient(path, choices=["3", "4", "5"])
            prompts = ["1 2", "1 3 2"]
            weights = mx.array([[1.0, -0.4, 0.0], [0.0, 0.5, -0.2]])
            data = [Datum(p, a) for p in prompts for a in c.choices]
            c.forward_backward_custom(
                data, lambda lp: -mx.sum(weights * mx.concatenate(lp).reshape(2, 3))
            )
            expected = c._grad.copy()
            c.zero_grad()
            b = c.prepare(data[::3])
            c.forward_backward_menu(
                b,
                lambda scores: -mx.sum(weights * nn.log_softmax(scores, axis=-1)),
                normalizer=1,
            )
            for k, g in expected.items():
                np.testing.assert_allclose(c._grad[k], g, atol=2e-6, rtol=2e-5)

    def test_complete_returns(self):
        c = TrainingClient(self.path, choices=["3", "4", "5"])
        x = [[1, 2], [1, 3, 2]]
        y = np.array([[3.0, 9.0, 5.0], [1.0, -2.0, 3.0]])
        batch = c.prepare_returns(x, y)
        shifted = c.prepare_returns(x, y + np.array([[10000.0], [-88.0]]))
        p = c.probabilities(batch)
        np.testing.assert_array_equal(p, c.probabilities(x))
        expected = -(p * (y - y.mean(1, keepdims=True))).sum() / 2
        self.assertAlmostEqual(c.forward_backward(batch)["loss"], expected, places=5)
        self.assertEqual(c.forward(batch), c.forward(shifted))
        c.optim_step()
        self.assertLess(c.forward(batch)["loss"], expected)
        for invalid in [y[:, :2], y * np.inf, []]:
            with self.assertRaises(ValueError):
                c.prepare_returns(x, invalid)
        with self.assertRaises(ValueError):
            TrainingClient(self.path, choices=["3", "4"]).probabilities(batch)

    def test_dense_loss_and_gradients(self):
        for path in (self.path, self.fixture("qwen2", True)):
            c = TrainingClient(path)
            batch = c.prepare(self.data)
            for _ in range(2):

                def dense():
                    # Project every token without padding, then score answer tokens.
                    value = 0.0
                    for d in self.data:
                        tokens = mx.array(d.prompt + d.completion)
                        logits = c._model(tokens[None, :-1])[0]
                        nll = nn.losses.cross_entropy(
                            logits, tokens[1:], reduction="none"
                        )
                        value += mx.sum(nll[-len(d.completion) :] * mx.array(d.weights))
                    return value

                expected, grads = nn.value_and_grad(c._model, dense)()
                actual = c.forward_backward(batch)
                self.assertAlmostEqual(actual["loss"], float(expected) / 3.25, places=5)
                for k, t in tree_flatten(grads):
                    np.testing.assert_allclose(
                        np.array(c._grad[k]), np.array(t), atol=3e-6
                    )
                c.optim_step()

    def test_accumulation_clipping_and_resume(self):
        a, b = [TrainingClient(self.path, clip=0.01) for _ in range(2)]
        for d in self.data:
            a.forward_backward([d])
        b.forward_backward(self.data)
        a.optim_step()
        b.optim_step()
        for k, p in a._params().items():
            np.testing.assert_allclose(np.array(p), np.array(b._params()[k]), atol=3e-6)
        self.assertAlmostEqual(
            float(mx.sqrt(sum((t * t).sum() for t in a._m.values()))), 0.001, places=6
        )
        state = self.root / "train.safetensors"
        a.save_state(state)
        b.load_state(state)
        for c in (a, b):
            c.forward_backward(self.data)
            c.optim_step()
        for k, p in a._params().items():
            np.testing.assert_array_equal(np.array(p), np.array(b._params()[k]))
        with self.assertRaises(ValueError):
            TrainingClient(self.path, rank=2).load_state(state)

    def test_sample_export_and_roundtrip(self):
        from mlx_lm.tuner.utils import load_adapters
        from mlx_lm.utils import load_model

        c = TrainingClient(self.path)
        c.forward_backward(self.data)
        c.optim_step()
        c.export(self.root / "adapter")
        with self.assertRaises(FileExistsError):
            c.export(self.root / "adapter")
        model, _ = load_model(self.path)
        model = load_adapters(model, str(self.root / "adapter"))
        model.eval()
        x = mx.array([[1, 2, 3]])
        np.testing.assert_array_equal(np.array(model(x)), np.array(c._model(x)))
        s = c.sample("1 2", max_tokens=5, temperature=1, seed=15)
        self.assertEqual(
            s["tokens"],
            c.sample([1, 2], max_tokens=5, temperature=1, seed=15)["tokens"],
        )
        scores = c.forward([Datum([1, 2], s["tokens"])])
        np.testing.assert_allclose(s["logprobs"], scores["logprobs"][0], atol=5e-6)

    def test_on_policy_and_rejections(self):
        c = TrainingClient(self.path)
        d = Datum([1], [2, 3], [1.0, -1.0])
        with self.assertRaises(ValueError):
            c.prepare([d])
        for bad in [
            Datum([], [1]),
            Datum([1], [32]),
            Datum([1], [2], [float("inf")]),
            Datum([1], [2], [0.0]),
            Datum([1], [2], [1.0, 2.0]),
        ]:
            with self.assertRaises(ValueError):
                c.forward([bad])
        with self.assertRaises(ValueError):
            c.optim_step()
        with self.assertRaises(ValueError):
            c.forward(TrainingClient(self.path).prepare(self.data))
        result = c.forward_backward([d], loss_fn="reinforce")
        a, b = result["logprobs"][0]
        self.assertAlmostEqual(result["loss"], (b - a) / 2, places=6)
        with self.assertRaises(ValueError):
            c.forward_backward(self.data)
        with self.assertRaises(ValueError):
            c.save_state(self.root / "pending.safetensors")
        c.zero_grad()
        with self.assertRaises(ValueError):
            c.optim_step()

    def test_restricted_choices_and_restore(self):
        for path in (self.path, self.fixture("qwen2", True)):
            choices = ["6", "4", "1"]
            c = TrainingClient(path, choices=choices)
            prompts = [[1], [1, 2, 3, 4]]
            p = c.probabilities(prompts)
            for i, prompt in enumerate(prompts):
                logits = c._model(mx.array([prompt]))[0, -1, mx.array([6, 4, 1])]
                np.testing.assert_allclose(
                    p[i], np.array(mx.softmax(logits)), atol=1e-6
                )
            with self.assertRaises(ValueError):
                c.forward([Datum([1], [3])])
            c.forward_backward([Datum("1", "4")])
            c.optim_step()
            state = self.root / "menu.safetensors"
            c.save_state(state)
            loaded = TrainingClient.restore(path, state)
            np.testing.assert_array_equal(
                loaded.probabilities(prompts), c.probabilities(prompts)
            )
            s = loaded.sample([1])
            self.assertEqual(s["text"], choices[c.probabilities([[1]])[0].argmax()])
            with self.assertRaises(ValueError):
                TrainingClient(path, choices=choices[::-1]).load_state(state)

    def test_cli_validation_and_export(self):
        from macfit.language_cli import run
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        import io

        data = self.root / "train.jsonl"
        data.write_text(json.dumps({"prompt": "1", "answer": "2"}))
        val = self.root / "val.jsonl"
        val.write_text(json.dumps({"prompt": "3", "answer": "2"}))
        a = SimpleNamespace(
            command="train",
            data=data,
            validation=data,
            model=self.path,
            out=self.root / "run",
            layers=1,
            rank=2,
            seed=0,
            lr=0.001,
            epochs=2,
            batch_size=1,
            choices=["1", "2"],
        )
        with self.assertRaises(ValueError):
            run(a)
        self.assertFalse(a.out.exists())
        a.validation = val
        with redirect_stdout(io.StringIO()):
            run(a)
        result = json.loads((a.out / "report.json").read_text())
        self.assertEqual(len(result["history"]), 3)
        self.assertEqual(
            result["selected_epoch"],
            min(result["history"], key=lambda row: row["validation"])["epoch"],
        )
        self.assertEqual(
            TrainingClient.restore(self.path, a.out / "best.safetensors").steps,
            result["selected_epoch"],
        )
        self.assertTrue((a.out / "adapter" / "adapters.safetensors").is_file())
        with self.assertRaises(FileExistsError):
            run(a)

    def test_rollout_reuse_and_policy_version(self):
        c = TrainingClient(self.path, choices=["2", "3"])
        prompts = ["1", "1 3", "2"]
        r = c.rollout(prompts, seed=57)
        p = c.probabilities(prompts)
        np.testing.assert_allclose(
            np.log([p[i, c.choices.index(a)] for i, a in enumerate(r.actions)]),
            r.logprobs,
            atol=1e-6,
        )
        adv = [1.0, -2.0, 3.0]
        ppo = r.training_batch(adv)
        on_policy = r.training_batch(adv, loss_fn="reinforce")
        result = c.forward_backward(ppo)
        self.assertAlmostEqual(result["loss"], -2 / 3, places=5)
        gradient = c._grad
        c.zero_grad()
        c.forward_backward(on_policy)
        for k, v in gradient.items():
            np.testing.assert_allclose(np.array(v), np.array(c._grad[k]), atol=2e-6)
        c.optim_step()
        with self.assertRaises(ValueError):
            c.forward_backward(on_policy)
        result = c.forward_backward(ppo)
        ratio = np.exp(np.ravel(result["logprobs"]) - r.logprobs)
        expected = -np.mean(np.minimum(ratio * adv, np.clip(ratio, 0.8, 1.2) * adv))
        self.assertAlmostEqual(expected, result["loss"], places=5)
        c.optim_step()
        with self.assertRaises(ValueError):
            c.forward_backward([Datum([1], [2], [1], [0.1])], loss_fn="ppo")

    def test_clipping_and_importance_gradients(self):
        from macfit.policy import policy_loss

        ratios = np.array([0.5, 0.5, 0.9, 1.1, 1.5, 1.5])
        a = np.array([1, -1, 1, -1, 1, -1], dtype="f")
        old = mx.full((6,), -2.0)
        lp = old + mx.array(np.log(ratios).astype("f"))
        for mode in ("importance_sampling", "ppo"):

            def f(z):
                return policy_loss(z, mx.array(a), old, mode)

            g = mx.grad(f)(lp)
            expected = -ratios * a
            if mode == "ppo":
                expected[[1, 4]] = 0
            np.testing.assert_allclose(np.array(g), expected, atol=2e-6)
        c = TrainingClient(self.path)
        s = c.sample([1, 2], temperature=1, seed=1, max_tokens=4)
        d = Datum([1, 2], s["tokens"], [0.5] * 4, s["logprobs"])
        result = c.forward_backward([d], loss_fn="importance_sampling")
        self.assertAlmostEqual(result["loss"], -0.5, places=5)

    def test_custom_loss_and_rejection(self):
        c = TrainingClient(self.path)
        data = [Datum([1, 2], [3, 4]), Datum([2], [5])]
        batch = c.prepare(data)
        expected = c.forward_backward(batch)
        g = c._grad
        c.zero_grad()

        def custom(lp):
            return -mx.sum(lp[0]) - mx.sum(lp[1])

        actual = c.forward_backward_custom(batch, custom, normalizer=3)
        self.assertAlmostEqual(expected["loss"], actual["loss"], places=6)
        for k in g:
            np.testing.assert_allclose(np.array(c._grad[k]), np.array(g[k]), atol=1e-6)
        c.zero_grad()
        with self.assertRaises(FloatingPointError):
            c.forward_backward_custom(data, lambda lp: mx.sum(lp[0]) * float("nan"))
        self.assertFalse(c._grad)
        with self.assertRaises(ValueError):
            c.forward_backward_custom(data, lambda lp: lp[0])
        c.forward_backward_custom(
            data, lambda lp: mx.logaddexp(mx.array(0.0), lp[1].sum() - lp[0].sum())
        )
        c.optim_step()

    def test_sample_many(self):
        prompts = [[1, 2], "3", [2, 4], [3, 2, 1], [1, 2]]
        for path in (self.path, self.fixture("qwen2", True)):
            c = TrainingClient(path)
            c.forward_backward(self.data)
            c.optim_step()
            for temp in (0.0, 0.85):
                kwargs = dict(max_tokens=6, temperature=temp)
                actual = c.sample_many(prompts, seed=31, **kwargs)
                for i, prompt in enumerate(prompts):
                    ref = c.sample(prompt, seed=31 + i, **kwargs)
                    self.assertEqual(actual[i]["tokens"], ref["tokens"])
                    self.assertEqual(actual[i]["text"], ref["text"])
                    np.testing.assert_allclose(
                        actual[i]["logprobs"], ref["logprobs"], atol=5e-6
                    )
            c.eos = {actual[0]["tokens"][0]}
            stopped = c.sample_many(prompts, seed=31, **kwargs)
            self.assertEqual(len(stopped[0]["tokens"]), 1)
            for row, before in zip(stopped, actual):
                original = before["tokens"]
                eos = next(iter(c.eos))
                self.assertEqual(
                    row["tokens"],
                    original[: original.index(eos) + 1]
                    if eos in original
                    else original,
                )

    def test_sample_many_menu_and_limits(self):
        c = TrainingClient(self.path, choices=["2", "4", "6"])
        prompts = [[1, 2]] * 17
        outputs = c.sample_many(prompts, temperature=1, seed=2)
        for i, result in enumerate(outputs):
            ref = c.sample(prompts[i], temperature=1, seed=2 + i)
            self.assertEqual(result["tokens"], ref["tokens"])
            self.assertEqual(result["text"], ref["text"])
            np.testing.assert_allclose(result["logprobs"], ref["logprobs"], atol=5e-6)
        self.assertEqual(c.sample_many([]), [])
        for kwargs in (
            dict(seed=-1),
            dict(max_tokens=0),
            dict(temperature=float("nan")),
        ):
            with self.assertRaises(ValueError):
                c.sample_many(prompts, **kwargs)
        with self.assertRaises(ValueError):
            c.sample_many([[1] * 128])

    def test_paired_returns(self):
        from macfit import MenuPolicy

        def make():
            return MenuPolicy(
                TrainingClient(self.path, choices=["3", "4", "5"]),
                ["1 2", "1 3 2"],
                temperature=1.7,
                exploration=0.12,
            )

        p, q = make(), make()
        rows = [(0, [0, 1, 0]), (0, [2, 0, 1]), (1, [1, 0, -2])]
        ticket = p.snapshot()
        for bad in [[], [(0, [0, 1])], [(1, [1, np.nan, 0])], [(2, [1, 2, 3])]]:
            with self.assertRaises(ValueError):
                p.update_returns(ticket, bad)
        for _ in range(3):
            a, b = p.snapshot(), q.snapshot()
            events = []
            for i, y in rows:
                for j, r in enumerate(y):
                    events.append((i, j, len(y) * b[i, j] * (r - b[i] @ y)))
            stats = p.update_returns(a, rows)
            q.update(b, events)
            self.assertEqual(stats["events"], 3)
            self.assertEqual(stats["bins"], 2)
            np.testing.assert_allclose(p.snapshot(), q.snapshot(), atol=2e-5, rtol=0)
            with self.assertRaises(ValueError):
                p.update_returns(a, rows)
