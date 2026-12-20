"""Independent float64 oracle, using an explicit softmax Jacobian and full LoRA matrix."""

import json

import mlx.core as mx
import numpy as np

from macfit import Client


def oracle(w, x, y, a, b, cap, mode):
    h = x @ (w.T + a @ b)
    v = np.tanh(h / cap)
    z = cap * v
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    p = exp / exp.sum(axis=1, keepdims=True)
    jac = np.stack([np.diag(row) - np.outer(row, row) for row in p])
    if mode == "sft":
        t = np.eye(len(w))[y]
        value = -(t * np.log(p)).sum(1).mean()
        dp = -t / p
    else:
        value = -(p * y).sum(1).mean() + y.mean()
        dp = -y
    dz = np.einsum("bi,bij->bj", dp, jac)
    dw = x.T @ ((1 - v * v) * dz / len(x))
    return value, p, [dw @ b.T, a.T @ dw]


def verify():
    rng = np.random.default_rng(7412)
    errs = dict(
        loss=0.0,
        grad=0.0,
        probability=0.0,
        first_moment=0.0,
        second_moment=0.0,
        gradient_fd=0.0,
    )

    def track(k, a, b):
        error = float(np.max(np.abs(a - b)))
        if not np.isfinite(error):
            raise FloatingPointError(k)
        errs[k] = max(errs[k], error)

    for i in range(128):
        mode = ["sft", "rl"][i % 2]
        n, h, k, r = [
            int(rng.integers(lo, hi)) for lo, hi in [(1, 25), (3, 81), (2, 14), (1, 8)]
        ]
        w = rng.normal(0, h**-0.5, (k, h)).astype("f")
        x = rng.normal(size=(n, h)).astype("f")
        y = (
            rng.integers(k, size=n)
            if mode == "sft"
            else rng.normal(size=(n, k)).astype("f")
        )
        cap = [1.0, 3.0, 30.0][i % 3]
        client = Client.from_features(w, rank=r, cap=cap, seed=i)
        tr = client._trainer(mode)
        tr.p["B"] = mx.array(rng.normal(0, 0.1, (r, k)).astype("f"))
        batch = client.prepare(mode, x, y)
        args = (
            w.astype(float),
            x.astype(float),
            y.astype(float) if mode == "rl" else y,
        )

        def arrays(p):
            return [np.array(p[j]).astype(float) for j in ("A", "B")]

        a, b = arrays(tr.p)
        value, probs, grad = oracle(*args, a, b, cap, mode)
        track("probability", probs, client.probabilities(x))
        direction = [rng.normal(size=v.shape) / np.sqrt(v.size) for v in (a, b)]

        def f(t):
            return oracle(*args, a + t * direction[0], b + t * direction[1], cap, mode)[
                0
            ]

        track(
            "gradient_fd",
            (f(0.00001) - f(-0.00001)) / 0.00002,
            sum(np.sum(u * v) for u, v in zip(grad, direction)),
        )
        result = batch.step()
        track("loss", result["first_batch_loss"], value)
        for m, v, g in zip(arrays(tr.m), arrays(tr.v), grad):
            track("grad", 10 * m, g)
            track("first_moment", m, 0.1 * g)
            track("second_moment", v, 0.001 * g * g)
        after = oracle(*args, *arrays(tr.p), cap, mode)
        track("loss", result["final_loss"], after[0])
        track("probability", after[1], client.probabilities(x))
    report = {"cases": 128, "seed": 7412, "max_absolute_error": errs}
    print(json.dumps(report, indent=2))
    if any(not np.isfinite(v) or v > 1e-5 for v in errs.values()):
        raise ValueError(report)
    return report


if __name__ == "__main__":
    verify()
