"""High-level in-process API. Nothing starts a server or requires a hosted account."""

import hashlib
import json
import sys
import weakref
from pathlib import Path

import mlx.core as mx
import numpy as np

from .guard import check
from .inkling import Encoder
from .small import Prepared
from .train import Head, Trainer

_FEATURE_CACHE_BYTES = 16 << 20


class Client:
    def __init__(
        self,
        model,
        choices=None,
        *,
        rank=4,
        lr=0.0005,
        seed=0,
        cache=None,
        batch_rows=1,
    ):
        from tokenizers import Tokenizer

        check()
        self.encoder = Encoder(
            model, cache or Path.home() / ".cache/macfit", batch_rows=batch_rows
        )
        self.tok = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
        self.choices = list(choices) if choices is not None else None
        ids = None
        if self.choices is not None:
            ids = [self.tokens(c) for c in self.choices]
            if any(len(a) != 1 for a in ids):
                raise ValueError("Each action must be one token, e.g. A, B")
            ids = [a[0] for a in ids]
        config = json.loads((Path(model) / "config.json").read_text())["text_config"]
        self.head = Head(
            self.encoder.projection(ids),
            identity=[self.encoder.id, ids] + ([batch_rows] if batch_rows != 1 else []),
            rank=rank,
            seed=seed,
            cap=config["final_logit_softcapping"],
        )
        self._setup(lr, seed)

    @classmethod
    def from_features(cls, weight, *, rank=4, lr=0.0005, seed=0, cap=30.0):
        """For frozen features from an independent encoder. Weight is [actions,hidden]."""
        self = cls.__new__(cls)
        w = np.ascontiguousarray(weight, dtype="f")
        if w.ndim != 2 or len(w) < 2 or not w.shape[1] or not np.isfinite(w).all():
            raise ValueError("Bad output matrix")
        self.choices = list(range(len(w)))
        self.encoder = None
        self.head = Head(
            mx.array(w),
            identity=hashlib.sha256(w.tobytes()).hexdigest(),
            rank=rank,
            seed=seed,
            cap=cap,
        )
        self._setup(lr, seed)
        return self

    def _setup(self, lr, seed):
        self._last_features = None
        self._last_job = None
        self.trainer = None
        self.lr = lr
        self.seed = seed

    def tokens(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def features(self, prompts):
        x = self._features(prompts)
        return x.copy() if self.encoder is not None else x

    def _features(self, prompts):
        """Reuse the last text batch for this frozen encoder and tokenizer."""
        if self.encoder is None:
            x = np.asarray(prompts, dtype="f")
            if (
                x.ndim != 2
                or not len(x)
                or x.shape[1] != self.head.w.shape[1]
                or not np.isfinite(x).all()
            ):
                raise ValueError("Expected a nonempty finite [batch, hidden] matrix")
            return x
        if isinstance(prompts, (str, bytes)):
            raise ValueError("Wrap text prompts in a batch")
        prompts = tuple(prompts)
        # Tokenizers also accept mutable inputs such as lists of string pairs.
        cacheable = all(type(p) is str for p in prompts)
        key = (self.encoder, self.tok, prompts)
        cached = self._last_features
        if cacheable and cached is not None and cached[0] == key:
            return cached[1]
        ids = [self.tokens(p) for p in prompts]
        x = np.concatenate(self.encoder.encode([(a, [len(a)]) for a in ids]))
        if cacheable:
            size = x.nbytes + sys.getsizeof(prompts) + sum(map(sys.getsizeof, prompts))
            if size <= _FEATURE_CACHE_BYTES:
                x.flags.writeable = False
                self._last_features = key, x
        return x

    def _trainer(self, mode):
        if self.trainer is None or self.trainer.mode != mode:
            if self.trainer is not None:
                self.head.params = dict(self.trainer.p)
            self.trainer = Trainer(self.head, mode, self.lr)
            self.trainer.meta.update(seed=self.seed)
        return self.trainer

    def _update(self, mode, x, y, steps, batch_size, checkpoint):
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if batch_size is None:
            batch_size = len(x) if self.choices is not None else 8
        if (
            type(batch_size) is not int
            or batch_size < 1
            or (self.choices is None and batch_size > 64)
        ):
            raise ValueError(
                "Expected positive batch size (up to 64 for full vocabulary)"
            )
        fast = (
            self.choices is not None
            and mode != "reinforce"
            and batch_size >= len(x)
            and len(x) <= 16384
            and x.ndim == 2
            and x.shape[1] <= 16384
            and len(self.choices) <= 256
            and self.head.params["A"].shape[1] <= 256
        )
        if fast:
            # Compare contents, never object IDs. Callers can edit either array.
            targets = np.asarray(y)
            cached = self._last_job
            if cached is not None:
                job, prior, source = cached
                if (
                    job.batch.tr is self.trainer
                    and job.mode == mode
                    and prior.dtype == targets.dtype
                    and np.array_equal(prior, targets)
                    and (source is x or np.array_equal(job.batch.x, x))
                ):
                    return job.step(steps, checkpoint=checkpoint)
            job = Prepared(weakref.proxy(self), mode, x, targets)
            self._last_job = None
            if (
                x.nbytes + targets.nbytes + 8 * len(x) * len(self.choices)
                <= _FEATURE_CACHE_BYTES
            ):
                # Only the private immutable text cache permits an identity shortcut.
                source = (
                    x
                    if self._last_features is not None and self._last_features[1] is x
                    else None
                )
                self._last_job = job, targets.copy(), source
            return job.step(steps, checkpoint=checkpoint)

        batch = self.head.prepare(x, y, mode)
        tr = self._trainer(mode)
        for i, v in enumerate(tr.fit(batch, steps, batch_size, self.seed, checkpoint)):
            if i == 0:
                first = v
        backend = "mlx"
        # Evaluate final loss in chunks for the unmasked vocabulary.
        limit = min(batch_size, 32) if self.choices is None else min(batch_size, 4096)
        last = sum(
            tr.evaluate(*(a[i : i + limit] for a in batch)) * min(limit, len(x) - i)
            for i in range(0, len(x), limit)
        ) / len(x)
        return dict(
            mode=mode,
            backend=backend,
            steps=tr.steps,
            examples=len(x),
            first_batch_loss=first,
            final_loss=last,
        )

    def prepare(self, mode, prompts, targets):
        """Prepare fixed choice data once. Each step() performs one full Adam update."""
        if self.choices is None or mode not in ("sft", "rl"):
            raise ValueError("Expected constrained SFT or RL")
        if mode == "sft":
            targets = [self.choices.index(a) for a in targets]
        return Prepared(self, mode, self._features(prompts), targets)

    def sft(self, prompts, answers, *, steps=1, batch_size=None, checkpoint=None):
        if len(prompts) != len(answers) or not len(prompts):
            raise ValueError("One answer per prompt")
        if self.choices is not None:
            y = [self.choices.index(a) for a in answers]
            x = self._features(prompts)
        else:
            requests = []
            y = []
            for prompt, answer in zip(prompts, answers):
                p, a = self.tokens(prompt), self.tokens(answer)
                if not a or not p:
                    raise ValueError("Empty prompt or answer")
                requests.append((p + a, list(range(len(p), len(p) + len(a)))))
                y.extend(a)
            x = np.concatenate(self.encoder.encode(requests))
        return self._update("sft", x, y, steps, batch_size, checkpoint)

    def fit_binary(self, prompts, answers, *, ridge=0.01):
        """Fit a fresh two-choice least-squares classifier, replacing the adapter.

        The target is the uncapped A minus B margin. Regularization is relative
        to mean squared feature norm. Adam moments restart at zero.
        """
        if self.choices is None or len(self.choices) != 2:
            raise ValueError("Expected two choices")
        y = np.asarray([self.choices.index(a) for a in answers])
        x = self._features(prompts)
        self.head.prepare(x, y, "sft")
        coefficient = binary_weights(x, y, ridge)
        w = np.asarray(self.head.w)
        a = np.zeros(self.head.params["A"].shape, dtype="f")
        b = np.zeros(self.head.params["B"].shape, dtype="f")
        a[:, 0] = coefficient - (w[0].astype(float) - w[1])
        b[0] = (0.5, -0.5)
        if not np.isfinite(a).all():
            raise FloatingPointError("Unrepresentable adapter")
        tr = Trainer(self.head, "sft", self.lr)
        tr.meta.update(seed=self.seed)
        tr.p.update(A=mx.array(a), B=mx.array(b))
        self.trainer = tr
        self._last_job = None
        return self

    def rl(self, prompts, returns, *, steps=1, batch_size=None, checkpoint=None):
        if self.choices is None:
            raise ValueError("Expected a finite list of choices")
        return self._update(
            "rl", self._features(prompts), returns, steps, batch_size, checkpoint
        )

    def reinforce(self, prompts, actions, advantages, *, checkpoint=None):
        if self.choices is None:
            raise ValueError("Choose a finite menu")
        y = np.column_stack(([self.choices.index(a) for a in actions], advantages))
        return self._update(
            "reinforce", self._features(prompts), y, 1, len(prompts), checkpoint
        )

    def sft_predict(
        self, prompts, answers, queries, *, steps=1, batch_size=None, checkpoint=None
    ):
        """Encode once, fit on training rows only, then score the separate queries."""
        if self.choices is None or self.encoder is None:
            raise ValueError("Expected finite text choices")
        if not len(prompts) or len(prompts) != len(answers) or not len(queries):
            raise ValueError("Expected labeled prompts and nonempty queries")
        y = [self.choices.index(a) for a in answers]
        n = len(y)
        x = self._features([*prompts, *queries])
        stats = self._update("sft", x[:n], y, steps, batch_size, checkpoint)
        return stats, self._probabilities(x[n:])

    def probabilities(self, prompts):
        return self._probabilities(self._features(prompts))

    def _probabilities(self, x):
        if self.choices is None and len(x) > 32:
            raise ValueError("Use 32 or fewer full-vocabulary prompts")
        p = self.trainer.p if self.trainer is not None else self.head.params
        result = np.array(mx.softmax(self.head.predict(p, mx.array(x)), axis=-1))
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite output probabilities")
        return result

    def sample(self, prompts, *, seed):
        if self.choices is None:
            raise ValueError("Choose a finite menu")
        rng = np.random.default_rng(seed)
        return [
            self.choices[rng.choice(len(row), p=row)]
            for row in self.probabilities(prompts)
        ]

    def save(self, path):
        if self.trainer is None:
            raise ValueError("Train before saving")
        self.trainer.save(path)

    def load(self, path):
        _, meta = mx.load(str(path), return_metadata=True)
        mode = json.loads(meta["macfit"])["mode"]
        if mode not in ("sft", "rl", "reinforce"):
            raise ValueError("Invalid checkpoint objective")
        # A failed load must leave the current trainer and its jobs intact.
        candidate = Trainer(self.head, mode, self.lr)
        candidate.meta.update(seed=self.seed)
        candidate.restore(path)
        self.trainer = candidate
        self._last_job = None
        return self


def binary_weights(x, labels, ridge):
    """Solve the regularized normal equations on the smaller axis."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected finite positive ridge")
    x = np.asarray(x, dtype=float)
    n, h = x.shape
    if min(n, h) > 4096:
        raise ValueError("Use SFT for large systems")
    y = 1.0 - 2.0 * labels
    scale = np.sum(x * x) / n
    if not scale:
        raise ValueError("Expected nonzero features")
    gram = x @ x.T if n <= h else x.T @ x
    gram.flat[:: len(gram) + 1] += ridge * scale
    if n <= h:
        return x.T @ np.linalg.solve(gram, y)
    return np.linalg.solve(gram, x.T @ y)
