"""Small context-free baseline for complete action-return tables."""

import json
from pathlib import Path
import numpy as np


class MenuRanker:
    """Estimate relative returns from words shared across action names.

    This model ignores the state. Use it to measure how much of a task is
    explained by the action labels alone. Scores are in return units.
    """

    def __init__(self):
        self.weights = None

    @staticmethod
    def _words(menu):
        if isinstance(menu, str):
            raise ValueError("Expected a sequence of actions")
        labels = list(menu)
        if len(labels) < 2 or any(
            not isinstance(x, str) or not x.strip() for x in labels
        ):
            raise ValueError("Expected at least two nonempty action names")
        return [sorted(set(x.casefold().split())) for x in labels]

    def fit(self, menus, returns, *, ridge=1.0):
        """Minimize squared within-menu score error with L2 regularization."""
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("Expected positive ridge")
        rows = [self._words(m) for m in menus]
        vocab = sorted({word for m in rows for a in m for word in a})
        if not 1 <= len(vocab) <= 2048:
            raise ValueError("Expected a small action vocabulary of 1 to 2048 words")
        index = {w: i for i, w in enumerate(vocab)}
        gram = np.eye(len(vocab)) * ridge
        rhs = np.zeros(len(vocab))
        for m, r in zip(rows, returns, strict=True):
            y = np.asarray(r, dtype=float)
            if y.shape != (len(m),) or not np.isfinite(y).all():
                raise ValueError("One finite return required per action")
            x = np.zeros((len(m), len(vocab)))
            for i, a in enumerate(m):
                x[i, [index[w] for w in a]] = 1
            x -= x.mean(axis=0)
            gram += x.T @ x
            rhs += x.T @ (y - y.mean())
        w = np.linalg.solve(gram, rhs)
        if not np.isfinite(w).all():
            raise FloatingPointError("Nonfinite fit")
        self.weights = dict(zip(vocab, w.tolist()))
        return self

    def scores(self, menu):
        if self.weights is None:
            raise ValueError("Fit a policy first")
        return [sum(self.weights.get(w, 0.0) for w in a) for a in self._words(menu)]

    def save(self, path):
        if self.weights is None:
            raise ValueError("Fit a policy first")
        Path(path).write_text(json.dumps(self.weights, allow_nan=False))

    @classmethod
    def load(cls, path):
        w = json.loads(Path(path).read_text())
        if (
            not isinstance(w, dict)
            or not w
            or any(
                type(x) not in (int, float) or not np.isfinite(x) for x in w.values()
            )
        ):
            raise ValueError("Invalid action policy")
        model = cls()
        model.weights = w
        return model
