"""Optional fused forward/backward for the finite-choice RL head.

Inputs are uncapped scores XWᵀ + (XA)B and fixed returns, both [rows, actions].
This explicit VJP is for training the head, not for differentiating returns.
"""

from functools import lru_cache

import mlx.core as mx
import numpy as np


def _loss(raw, returns, cap):
    scores = cap * mx.tanh(raw / cap)
    centered = returns - mx.mean(returns, axis=-1, keepdims=True)
    return -mx.mean(mx.sum(mx.softmax(scores, axis=-1) * centered, axis=-1))


_reference = mx.compile(mx.value_and_grad(_loss))


@lru_cache(maxsize=1)
def _kernel():
    # One complete SIMD group per row. Inactive lanes must participate in
    # every reduction but add no mass to the softmax denominator.
    return mx.fast.metal_kernel(
        name="macfit_expected_return",
        input_names=["raw", "rewards", "cap"],
        output_names=["loss", "grad"],
        source="""
        uint row = thread_position_in_grid.x / 32;
        uint lane = thread_position_in_grid.x % 32;
        uint k = raw_shape[1];
        uint i = row * k + lane;
        bool active = lane < k;
        float r = active ? rewards[i] : 0.f;
        float b = simd_sum(r) / float(k);
        float y = active ? r - b : 0.f;
        float t = active ? metal::tanh(raw[i] / cap) : 0.f;
        float z = active ? cap * t : -INFINITY;
        float top = simd_max(z);
        float e = active ? metal::exp(z - top) : 0.f;
        float p = e / simd_sum(e);
        float value = simd_sum(p * y);
        if (lane == 0) loss[row] = -value;
        if (active) {
            grad[i] = p * (value - y) * (1.f - t*t) / float(raw_shape[0]);
        }
        """,
    )


def metal_available():
    return (
        mx.metal.is_available()
        and hasattr(mx.fast, "metal_kernel")
        and mx.default_device() == mx.gpu
    )


def policy_loss_and_grad(raw, returns, cap=30.0, *, metal=True):
    """Return mean negative centered return and gradient w.r.t. FP32 raw scores.

    Set metal=False for the compiled MLX reference. Unsupported dimensions or
    devices use that implementation automatically. Like Trainer, callers must
    reject nonfinite updates before committing optimizer state.
    """
    if (
        raw.ndim != 2
        or raw.shape != returns.shape
        or not raw.shape[0]
        or raw.shape[1] < 2
    ):
        raise ValueError("Expected matching [rows, choices] arrays")
    if raw.dtype != mx.float32 or returns.dtype != mx.float32:
        raise ValueError("Expected float32 scores and returns")
    if not 0 < cap <= np.finfo("f").max or np.float32(cap) == 0:
        raise ValueError("Expected finite positive float32 cap")
    n, k = raw.shape
    cap = mx.array(cap, dtype=mx.float32)
    if not metal or k > 32 or n >= 2**26 or not metal_available():
        return _reference(raw, returns, cap)
    loss, grad = _kernel()(
        inputs=[raw, returns, cap],
        grid=(32 * n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,), raw.shape],
        output_dtypes=[mx.float32, mx.float32],
    )
    return mx.mean(loss), grad
