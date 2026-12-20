"""Adapter to the project's two-pass recurrent Polytopia branch."""

import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from .guard import check
from .inkling import fingerprint


class Board:
    def __init__(self, base, hub, core_factory, patch=None):
        patch = patch or Path(hub) / "v3.safetensors"
        check()
        self.core = core_factory(base)
        self.params = mx.load(str(patch))
        if self.params.keys() != self.core.orig.keys() or any(
            x.shape != self.core.orig[k].shape for k, x in self.params.items()
        ):
            raise ValueError("Invalid recurrent patch")
        self.identity = {
            "kind": "board",
            "base": fingerprint(base),
            "patch": hashlib.sha256(Path(patch).read_bytes()).hexdigest(),
            "contexts": hashlib.sha256(
                (Path(hub) / "contexts.npz").read_bytes()
            ).hexdigest(),
        }

    def prepare(self, z, d, r, w, block=32):
        if (
            z.shape != (len(r), 37)
            or d.shape != (len(r), 32)
            or w.shape != r.shape
            or r.ndim != 1
            or not len(r)
            or not all(np.isfinite(x).all() for x in [z, d, r, w])
            or (w < 0).any()
        ):
            raise ValueError("Invalid board contrasts")
        d = d / np.maximum(1, np.linalg.norm(d, axis=1, keepdims=True))
        z, d, r, w = [mx.array(a.astype("f")) for a in [z, d, r, w]]
        refs = []
        for i in range(0, len(z), block):
            if i % (block * 10) == 0:
                check()
            b = self.core.forward(self.params, z[i : i + block])
            mx.eval(b)
            refs.append(b)
        return z, d, r, w, mx.concatenate(refs)

    def objective(self, mode, p, x, d, r, w, b):
        delta = 0.48 * (self.core.forward(p, x) - b)
        shift = (delta * d).sum(-1)
        if mode == "rl":
            return mx.mean(
                -w * r * (mx.sigmoid(shift) - 0.5)
                + 0.075 * shift**2
                + 0.035 * mx.mean(delta**2, axis=-1)
            )
        if mode == "sft":
            return mx.mean(w * mx.logaddexp(mx.zeros_like(shift), -shift * mx.sign(r)))
        raise ValueError(mode)


def contrasts(path):
    with np.load(path) as f:
        ix = f["terminal"].astype(bool)
        return tuple(
            f[k][ix]
            for k in ("seed", "state", "action_difference", "return_difference")
        )
