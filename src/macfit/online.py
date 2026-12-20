"""On-policy training over a fixed public prompt vocabulary."""

import hashlib
import json
import math
import mlx.core as mx
import numpy as np
from .language import Datum


class MenuPolicy:
    """Relative to a fresh client's frozen logits, start at uniform odds."""

    def __init__(self, client, prompts, *, temperature=2.0, exploration=0.05):
        client._boundary()
        if client.steps or not client.choices or isinstance(prompts, str):
            raise ValueError("Expected a fresh finite-choice client and prompt list")
        prompts = list(prompts)
        if not prompts or not all(isinstance(p, str) and p for p in prompts):
            raise ValueError("Expected nonempty text prompts")
        if not 0 < temperature < math.inf or not 0 <= exploration < 1:
            raise ValueError("Invalid temperature or exploration")
        self.client = client
        self._temperature = float(temperature)
        self._epsilon = float(exploration)
        self._shape = (len(prompts), len(client.choices))
        ids = [client._tokens(p) for p in prompts]
        self._context = dict(
            menu_v1=hashlib.sha256(json.dumps([prompts, ids]).encode()).hexdigest(),
            temperature=self._temperature,
            exploration=self._epsilon,
        )
        self._batches = []
        start = 0
        while start < len(ids):
            end = start
            width = min(16, client.context)
            while end < len(ids):
                width = max(width, len(ids[end]))
                if width * (end - start + 1) > 4096:
                    break
                end += 1
            if start == end:
                raise ValueError("Prompt exceeds batch capacity")
            batch = client.prepare(
                [Datum(p, client.choices[0]) for p in ids[start:end]]
            )
            base = mx.stop_gradient(client._scores(batch))
            mx.eval(base)
            self._batches.append((slice(start, end), batch, base))
            start = end
        self._table = None

    def _distribution(self, scores, base):
        return (1 - self._epsilon) * mx.softmax(
            (scores - base) / self._temperature, axis=-1
        ) + self._epsilon / self._shape[1]

    def snapshot(self):
        """Keep this immutable table as the ticket for exactly one update."""
        self.client._boundary()
        if self._table is None or self._revision is not self.client._revision:
            probs = np.concatenate(
                [
                    np.asarray(self._distribution(self.client._scores(b), base))
                    for _, b, base in self._batches
                ]
            ).astype(float)
            if not np.isfinite(probs).all():
                raise FloatingPointError("Nonfinite menu probabilities")
            probs /= probs.sum(1, keepdims=True)
            self._table = np.frombuffer(probs.tobytes(), dtype=float).reshape(
                self._shape
            )
            self._revision = self.client._revision
        return self._table

    def _check(self, snapshot):
        c = self.client
        c._boundary()
        if (
            snapshot is None
            or snapshot is not self._table
            or self._revision is not c._revision
        ):
            raise ValueError("Expected a fresh snapshot from this policy")

    def update(self, snapshot, events):
        """Consume (prompt index, choice index, signed advantage) events."""
        self._check(snapshot)
        sums = np.zeros(self._shape)
        counts = np.zeros(self._shape[0], dtype=int)
        for i, a, v in events:
            if (
                not isinstance(i, (int, np.integer))
                or not 0 <= i < self._shape[0]
                or not isinstance(a, (int, np.integer, np.bool_))
                or not 0 <= a < self._shape[1]
                or not math.isfinite(v)
            ):
                raise ValueError("Invalid prompt, action or advantage")
            sums[int(i), int(a)] += v
            counts[int(i)] += 1
        n = int(counts.sum())
        if not n or not np.all(np.abs(sums) <= np.finfo("f").max):
            raise ValueError("Expected representable, nonempty events")
        return self._commit(sums, counts, full=False)

    def update_returns(self, snapshot, rows):
        """One expected-return step over (prompt index, full ordered reward vector) rows.

        Use one row per independent decision. The menu order must match client.choices.
        """
        self._check(snapshot)
        sums = np.zeros(self._shape)
        counts = np.zeros(self._shape[0], dtype=int)
        for i, values in rows:
            y = np.asarray(values, dtype=float)
            if (
                not isinstance(i, (int, np.integer))
                or isinstance(i, bool)
                or not 0 <= i < len(sums)
                or y.shape != (self._shape[1],)
                or not np.all(np.abs(y) <= np.finfo("f").max)
            ):
                raise ValueError(
                    "Expected a valid prompt and complete finite reward vector"
                )
            sums[i] += y - y.mean()
            counts[i] += 1
        if not counts.any() or not np.all(np.abs(sums) <= np.finfo("f").max):
            raise ValueError("Expected representable, nonempty returns")
        return self._commit(sums, counts, full=True)

    def _commit(self, sums, counts, *, full):
        c = self.client
        n = int(counts.sum())
        loss = 0.0
        try:
            for rows, batch, base in self._batches:
                mass = int(counts[rows].sum())
                if not mass:
                    continue
                weights = mx.array(sums[rows].astype("f"))

                def objective(scores, base=base, weights=weights):
                    if full:
                        return -mx.sum(weights * self._distribution(scores, base))
                    if self._epsilon:
                        lp = mx.log(self._distribution(scores, base))
                    else:
                        delta = (scores - base) / self._temperature
                        lp = delta - mx.logsumexp(delta, axis=-1, keepdims=True)
                    return -mx.sum(weights * lp)

                result = c.forward_backward_menu(batch, objective, normalizer=mass)
                loss += result["loss"] * mass
            stats = c.optim_step()
        except Exception:
            c.zero_grad()
            raise
        self._table = None
        return dict(
            **stats, events=n, bins=int(np.count_nonzero(counts)), loss=loss / n
        )

    def save(self, path):
        self.client.save_state(path, context=self._context)

    def load(self, path):
        self.client.load_state(path, context=self._context)
        self._table = None
        return self
