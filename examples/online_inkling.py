"""Online binary REINFORCE over fixed public Inkling state descriptions.

Sample each (state, action) with the latest probabilities, collect advantages,
then call update once on that fresh batch. Never reuse the same trajectories.
"""

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from macfit import Client, ResidualAdapter, Trainer
from macfit.guard import tick
from macfit.inkling import BASE


class _Binary(ResidualAdapter):
    """Train final residual query and gain, keeping the A/B projection fixed."""

    def logits(self, p, keys, reference):
        # The unadapted policy has zero log odds in every bin. Take the
        # difference before projection to preserve small updates in FP32.
        shift = self._hidden(p, keys) - reference
        w = self.client.head.w
        change = shift @ (w[0] - w[1])
        # Limit log odds to +/-3 (at least 4.7% exploration for either action).
        half = 1.5 * mx.tanh(change / 3.0)
        return mx.stack([half, -half], axis=-1)

    def objective(self, mode, p, keys, reference, weights):
        z = self.logits(p, keys, reference)
        logp = z - mx.logsumexp(z, axis=1, keepdims=True)
        return -mx.sum(weights * logp)


class Policy:
    """A policy over an immutable, ordered list of public state prompts."""

    def __init__(
        self, prompts: list[str], *, lr=0.003, cache=Path(".cache/macfit")
    ):
        if (
            not prompts
            or isinstance(prompts, str)
            or any(not isinstance(p, str) or not p.strip() for p in prompts)
        ):
            raise ValueError("Expected nonempty state prompts")
        client = Client(
            BASE,
            choices=["A", "B"],
            cache=cache,
            batch_rows=64,
        )
        self.model = _Binary(client)
        self.keys = self.model._keys(self.model.features(prompts))
        self.reference = self.model._hidden(self.model.params, self.keys)
        mx.eval(self.keys, self.reference)
        self.trainer = Trainer(self.model, "reinforce", lr)
        self.trainer.meta.update(
            policy="binary-relative-v1",
            prompts=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        )
        self._table = None

    def probabilities(self):
        """Compile the current policy for all states, columns A then B."""
        if self._table is None:
            z = self.model.logits(self.trainer.p, self.keys, self.reference)
            p = np.array(mx.softmax(z, axis=-1)).astype(float)
            if not np.isfinite(p).all():
                raise FloatingPointError("Nonfinite policy")
            self._table = p / p.sum(axis=1, keepdims=True)
        return self._table.copy()

    def update(self, events):
        """Apply one Adam update for (state index, action index, advantage) rows."""
        if self._table is None:
            raise ValueError("Call probabilities before collecting a fresh rollout")
        tick()
        rows = np.asarray(events, dtype=float)
        if (
            rows.ndim != 2
            or rows.shape[1] != 3
            or not len(rows)
            or not np.isfinite(rows).all()
        ):
            raise ValueError(
                "Expected nonempty finite (state, action, advantage) triples"
            )
        n = len(self.keys)
        indices = rows[:, :2]
        if (
            np.any(indices != np.floor(indices))
            or np.any(indices < 0)
            or np.any(indices >= [n, 2])
        ):
            raise ValueError("Invalid state or action index")
        # At a fixed policy, repeated observations of the same state-action
        # have identical log probabilities. Sum their coefficients exactly
        # as in -mean(advantage * log pi(action | state)).
        weights = np.zeros((n, 2), dtype=float)
        np.add.at(weights, tuple(indices.astype(int).T), rows[:, 2] / len(rows))
        if not np.all(np.abs(weights) <= np.finfo("f").max):
            raise ValueError("Advantages exceed float32 range")
        loss = self.trainer.step(
            self.keys, self.reference, mx.array(weights.astype("f"))
        )
        self._table = None
        return dict(
            steps=self.trainer.steps,
            events=len(rows),
            bins=int(np.unique(indices[:, 0]).size),
            loss=loss,
        )

    def save(self, path):
        self.trainer.save(path)

    def load(self, path):
        self.trainer.restore(path)
        self._table = None
        return self
