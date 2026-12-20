"""Optional context-free ranker over frozen Inkling input token embeddings."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from .client import binary_weights
from .guard import check, tick
from .inkling import fingerprint, bf16_table, selected_rows
from .train import atomic


class PairRanker:
    """Learn a shared linear score for two strings. No transformer or generation."""

    def __init__(self, model):
        check()
        base = Path(model)
        self.identity = {"kind": "inkling-mean-pair-v1", "base": fingerprint(base)}
        self.tok = Tokenizer.from_file(str(base / "tokenizer.json"))
        self.table = bf16_table(base, "model.llm.embed.weight")
        self.coef = None

    def features(self, pairs):
        tick()
        rows = list(pairs)
        if not rows or any(isinstance(row, str) or len(row) != 2 for row in rows):
            raise ValueError("Expected pairs of nonempty candidate strings")
        texts = [text for row in rows for text in row]
        if not all(isinstance(t, str) and t for t in texts):
            raise ValueError("Expected nonempty candidate strings")
        unique = list(dict.fromkeys(texts))
        ids = [self.tok.encode(t, add_special_tokens=False).ids for t in unique]
        if any(
            not row or len(row) > 4096 or max(row) >= len(self.table) for row in ids
        ):
            raise ValueError("Invalid candidate tokens")
        pooled = {}
        offset = 0
        while offset < len(ids):
            tick()
            stop = offset
            tokens = []
            starts = []
            while stop < len(ids) and len(tokens) + len(ids[stop]) <= 4096:
                starts.append(len(tokens))
                tokens.extend(ids[stop])
                stop += 1
            x = selected_rows(self.table, tokens)
            means = (
                np.add.reduceat(x, starts, axis=0)
                / np.diff(starts + [len(tokens)])[:, None]
            )
            norms = np.linalg.norm(means, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Invalid candidate embedding")
            pooled.update(zip(unique[offset:stop], means / norms, strict=True))
            offset = stop
        return np.stack([pooled[a] - pooled[b] for a, b in rows])

    def fit(self, pairs, labels, *, ridge=1.0):
        x = self.features(pairs)
        y = np.asarray(labels)
        if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Expected one binary label per pair")
        coef = binary_weights(x, y, ridge).astype("f")
        if not np.isfinite(coef).all():
            raise FloatingPointError("Invalid coefficients")
        self.coef = coef
        return self

    def margins(self, pairs):
        """Positive favors the first option. Ties have zero margin."""
        if self.coef is None:
            raise ValueError("Fit or load a ranker first")
        return self.features(pairs) @ self.coef

    def save(self, path):
        if self.coef is None:
            raise ValueError("Fit or load a ranker first")
        atomic(path, {"coef": mx.array(self.coef)}, self.identity)

    def load(self, path):
        state, meta = mx.load(str(path), return_metadata=True)
        coef = np.array(state["coef"])
        if (
            json.loads(meta["macfit"]) != self.identity
            or coef.shape != (self.table.shape[1],)
            or coef.dtype != np.float32
            or not np.isfinite(coef).all()
        ):
            raise ValueError("Incompatible ranker")
        self.coef = coef
        return self
