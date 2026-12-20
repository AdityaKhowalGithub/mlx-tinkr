"""Accelerate-backed CPU path for repeated full-batch constrained-choice updates."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from .train import Head


@lru_cache(maxsize=1)
def _kernel():
    fn = ct.CDLL(str(Path(__file__).with_name("small.dylib"))).run_evaluated
    fn.argtypes = (
        [ct.c_int] * 5
        + [ct.c_float] * 2
        + [ct.c_int] * 3
        + [ct.POINTER(ct.c_float)] * 5
    )
    fn.restype = ct.c_int
    return fn


class SmallBatch:
    def __init__(self, tr, x, y):
        if not isinstance(tr.model, Head) or tr.mode not in ("sft", "rl"):
            raise ValueError("Expected SFT or expected-return choice trainer")
        self.tr = tr
        self.x = np.array(x, dtype="f", order="C", copy=True)
        self.y = np.array(y)
        self.w = np.array(tr.model.w.astype(mx.float32))
        tr.model.prepare(self.x, self.y, tr.mode)
        n, h = self.x.shape
        c = len(self.w)
        rank = tr.p["A"].shape[1]
        if max(n, h, c, rank) > 16384 or c > 256 or rank > 256:
            raise ValueError("Use MLX for large batches")
        self._shape = n, h, rank, c
        self.y = np.ascontiguousarray(
            np.eye(c, dtype="f")[self.y.astype(int)]
            if tr.mode == "sft"
            else self.y - self.y.mean(axis=1, keepdims=True),
            dtype="f",
        )
        self.raw = np.ascontiguousarray(self.x @ self.w.T)
        if not np.isfinite(self.raw).all() or not np.isfinite(self.y).all():
            raise ValueError("Nonfinite projected scores or centered returns")
        for a in (self.x, self.y, self.raw):
            a.flags.writeable = False
        self._run = _kernel()
        # Keep the buffers alive through the ctypes pointers. The data and
        # dimensions belong to this batch and never change between steps.
        self._inputs = tuple(
            a.ctypes.data_as(ct.POINTER(ct.c_float)) for a in (self.x, self.raw, self.y)
        )

    def run(self, count, *, evaluate=False):
        tr = self.tr
        if (
            type(evaluate) is not bool
            or type(count) is not int
            or count < 1
            or count > 256
            or not 0 <= tr.steps < 2**31 - count
        ):
            raise ValueError("Expected 1–256 steps")
        n, h, rank, c = self._shape
        # Copy before writing so rejected updates leave the trainer intact.
        current = tr._state
        if isinstance(current, np.ndarray):
            state = current.copy()
        else:
            arrays = [d[k] for d in current for k in ("A", "B")]
            if any(
                a.dtype != mx.float32 or a.shape != shape
                for a, shape in zip(arrays, [(h, rank), (rank, c)] * 3)
            ):
                raise ValueError("Invalid optimizer state")
            state = np.concatenate([np.asarray(a).ravel() for a in arrays])
        if (
            min(self._shape) < 1
            or state.dtype != np.float32
            or state.shape != (3 * rank * (h + c),)
            or not state.flags.c_contiguous
        ):
            raise ValueError("Invalid native state")
        losses = np.empty(count + int(evaluate), dtype="f")
        if self._run(
            *self._shape,
            int(tr.mode == "rl"),
            tr.model.cap,
            tr.meta["lr"],
            tr.steps,
            count,
            int(evaluate),
            *self._inputs,
            state.ctypes.data_as(ct.POINTER(ct.c_float)),
            losses.ctypes.data_as(ct.POINTER(ct.c_float)),
        ):
            raise FloatingPointError("Rejected update")
        tr._state = state
        tr.steps += count
        return losses


class Prepared:
    """Reuse immutable features and targets while reading current Adam state per call."""

    def __init__(self, client, mode, x, y):
        self.client = client
        self.mode = mode
        batch = client.head.prepare(x, y, mode)
        # A failed preparation must not discard a previous objective's Adam history.
        old, params = client.trainer, client.head.params
        try:
            self.batch = SmallBatch(client._trainer(mode), *batch)
        except Exception:
            client.trainer, client.head.params = old, params
            raise

    def step(self, steps=1, *, checkpoint=None):
        """Run full-batch Adam steps and return the first and final loss."""
        from .guard import tick

        b = self.batch
        tr = b.tr
        if self.client.trainer is not tr:
            raise RuntimeError("The training objective changed. Prepare a new batch.")
        if type(steps) is not int or steps < 1 or tr.steps + steps >= 2**31:
            raise ValueError(
                "Expected positive integer steps within the Adam step limit"
            )
        for i in range(0, steps, 128):
            tick()
            count = min(128, steps - i)
            losses = b.run(count, evaluate=i + count == steps)
            if checkpoint is not None:
                tr.save(checkpoint)
            if i == 0:
                initial = float(losses[0])
        final = losses[-1]
        return dict(
            mode=self.mode,
            backend="rust",
            steps=tr.steps,
            examples=len(b.x),
            first_batch_loss=initial,
            final_loss=float(final),
        )
