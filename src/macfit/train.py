"""Local functional MLX trainer. One trainer owns one set of weights and Adam state."""

import json
import os
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .guard import tick


def atomic(path, tensors, meta):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".safetensors", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        mx.save_safetensors(
            str(tmp), tensors, metadata={"macfit": json.dumps(meta, sort_keys=True)}
        )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def loss(logits, targets, mode):
    if mode == "sft":
        return nn.losses.cross_entropy(logits, targets, reduction="mean")
    if mode == "rl":
        # Exact gradient of expected return for a finite menu with all returns observed.
        return -mx.mean(
            mx.sum(
                mx.softmax(logits, axis=-1)
                * (targets - targets.mean(axis=-1, keepdims=True)),
                axis=-1,
            )
        )
    if mode == "reinforce":
        actions = targets[:, 0].astype(mx.int32)
        return mx.mean(
            nn.losses.cross_entropy(logits, actions, reduction="none") * targets[:, 1]
        )
    raise ValueError(mode)


class Head:
    """Output LoRA. Restrict the vocabulary only for explicitly constrained tasks."""

    def __init__(self, weight, *, identity, rank=4, cap=30.0, seed=0):
        if (
            type(rank) is not int
            or rank <= 0
            or not np.isfinite(cap)
            or not 0 < cap <= np.finfo("f").max
            or np.float32(cap) == 0
        ):
            raise ValueError("Bad rank or cap")
        self.w = weight.astype(mx.float32)
        self.cap = cap
        self.identity = dict(kind="head", identity=identity, rank=rank, cap=cap)
        n, h = weight.shape
        self.params = {
            "A": mx.array(
                np.random.default_rng(seed).normal(0, h**-0.5, (h, rank)).astype("f")
            ),
            "B": mx.zeros((rank, n)),
        }

    def predict(self, p, x):
        logits = (x @ self.w.T) + (x @ p["A"]) @ p["B"]
        return self.cap * mx.tanh(logits / self.cap)

    def objective(self, mode, p, x, y):
        return loss(self.predict(p, x), y, mode)

    def prepare(self, x, y, mode):
        x = np.asarray(x, dtype="f")
        y = np.asarray(y)
        n, h = self.w.shape
        if (
            x.ndim != 2
            or x.shape[1] != h
            or not len(x)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid feature or label data")
        shape = {"sft": (len(x),), "rl": (len(x), n), "reinforce": (len(x), 2)}
        if mode not in shape or y.shape != shape[mode]:
            raise ValueError("Bad target shape or mode")
        if mode != "rl":
            a = y if mode == "sft" else y[:, 0]
            if (a < 0).any() or (a >= n).any() or (a != np.floor(a)).any():
                raise ValueError("Bad action")
        with np.errstate(over="ignore"):
            y = y.astype("i" if mode == "sft" else "f")
        if not np.isfinite(y).all():
            raise ValueError("Targets outside float32 range")
        return mx.array(x), mx.array(y)


class Trainer:
    def __init__(self, model, mode, lr=0.0005, *, compile_step=True):
        if (
            not np.isfinite(lr)
            or not 0 < lr <= np.finfo("f").max
            or np.float32(lr) == 0
        ):
            raise ValueError("Invalid learning rate")
        self.model = model
        self.mode = mode
        self.meta = dict(model=model.identity, mode=mode, lr=lr, version=1)
        zeros = {k: mx.zeros_like(t) for k, t in model.params.items()}
        self._state = dict(model.params), zeros, dict(zeros)
        self.steps = 0
        grad = mx.value_and_grad(lambda p, *batch: model.objective(mode, p, *batch))

        def step(p, m, v, n, *batch):
            val, g = grad(p, *batch)
            m = {k: 0.9 * m[k] + 0.1 * a for k, a in g.items()}
            v = {k: 0.999 * v[k] + 0.001 * a * a for k, a in g.items()}
            updated = {
                k: t
                - lr * (m[k] / (1 - 0.9**n)) / (mx.sqrt(v[k] / (1 - 0.999**n)) + 1e-6)
                for k, t in p.items()
            }
            ok = mx.isfinite(val) & mx.all(
                mx.stack(
                    [mx.all(mx.isfinite(a)) for a in (*updated.values(), *v.values())]
                )
            )
            return val, updated, m, v, ok

        self._step = mx.compile(step) if compile_step else step

    def _mlx_state(self):
        # One authoritative representation. Materialize the six arrays only
        # on MLX access (including prediction, checkpoints and inspection).
        if isinstance(self._state, np.ndarray):
            a, b = self.model.params["A"], self.model.params["B"]
            self._state = tuple(
                {
                    "A": mx.array(row[: a.size].reshape(a.shape)),
                    "B": mx.array(row[a.size :].reshape(b.shape)),
                }
                for row in self._state.reshape(3, -1)
            )
        return self._state

    @property
    def p(self):
        return self._mlx_state()[0]

    @property
    def m(self):
        return self._mlx_state()[1]

    @property
    def v(self):
        return self._mlx_state()[2]

    def step(self, *batch):
        val, p, m, v, ok = self._step(
            self.p, self.m, self.v, mx.array(self.steps + 1, dtype=mx.float32), *batch
        )
        mx.eval(val, p, m, v, ok)
        if not bool(ok):
            raise FloatingPointError("Rejected nonfinite update")
        self._state = p, m, v
        self.steps += 1
        return float(val)

    def evaluate(self, *batch):
        return float(self.model.objective(self.mode, self.p, *batch))

    def save(self, path, *, weights_only=False):
        if weights_only:
            atomic(path, self.p, self.meta)
            return
        state = {
            prefix + k: t
            for prefix, d in [("p.", self.p), ("m.", self.m), ("v.", self.v)]
            for k, t in d.items()
        }
        atomic(path, state, dict(self.meta, steps=self.steps))

    def restore(self, path):
        state, metadata = mx.load(str(path), return_metadata=True)
        meta = json.loads(metadata["macfit"])
        steps = meta.pop("steps")
        if meta != self.meta or type(steps) is not int or not 0 <= steps < 2**31:
            raise ValueError("Incompatible checkpoint or training configuration")

        def read(prefix):
            d = {k: state[prefix + k] for k in self.p}
            if any(
                d[k].shape != self.p[k].shape or d[k].dtype != self.p[k].dtype
                for k in d
            ):
                raise ValueError("Incompatible tensor")
            return d

        p, m, v = read("p."), read("m."), read("v.")
        if not all(
            bool(mx.all(mx.isfinite(t)))
            for t in (*p.values(), *m.values(), *v.values())
        ) or any(bool(mx.any(t < 0)) for t in v.values()):
            raise ValueError("Invalid optimizer state")
        self._state = p, m, v
        self.steps = steps

    def fit(self, batch, steps, batch_size, seed=0, checkpoint=None, every=25):
        n = len(batch[0])
        if min(n, steps, batch_size, every) <= 0 or any(len(x) != n for x in batch):
            raise ValueError("Empty or inconsistent batch")
        per = (n + batch_size - 1) // batch_size
        epoch = -1
        for i in range(steps):
            e, j = divmod(self.steps, per)
            if e != epoch:
                indices = np.random.default_rng([seed, e]).permutation(n)
                epoch = e
            if i % 10 == 0:
                tick()
            ix = mx.array(indices[j * batch_size : (j + 1) * batch_size].astype("i"))
            value = self.step(*(x[ix] for x in batch))
            if checkpoint and (self.steps % every == 0 or i == steps - 1):
                self.save(checkpoint)
            yield value
