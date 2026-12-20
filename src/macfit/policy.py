"""Token-wise policy objectives and fixed behavior-policy records."""

from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np


def policy_loss(logp, advantages, old_logp, mode):
    """Return a sum. Normalization happens once across accumulated tokens."""
    if mode == "reinforce":
        return -mx.sum(logp * advantages)
    ratio = mx.exp(logp - old_logp)
    gain = ratio * advantages
    if mode == "ppo":
        gain = mx.minimum(gain, mx.clip(ratio, 0.8, 1.2) * advantages)
    elif mode != "importance_sampling":
        raise ValueError("Unsupported policy objective")
    return -mx.sum(gain)


@dataclass(frozen=True, repr=False)
class Rollout:
    """One sampled action per prompt, with the exact log probability at sampling."""

    actions: tuple[str, ...]
    logprobs: tuple[float, ...]
    _batch: object

    def training_batch(self, advantages, *, loss_fn="ppo"):
        """Attach fixed advantages without a second frozen encoder pass."""
        if loss_fn not in ("ppo", "importance_sampling", "reinforce"):
            raise ValueError("Expected a policy loss")
        a = np.array(advantages, dtype="f", copy=True)
        if a.shape != (len(self.actions),) or not np.isfinite(a).all():
            raise ValueError("Expected one finite advantage per sampled action")
        return replace(self._batch, weights=mx.array(a), mode=loss_fn)
