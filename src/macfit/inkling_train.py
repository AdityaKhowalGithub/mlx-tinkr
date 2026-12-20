"""Train Inkling 2's final residual attention query and RMSNorm gain.

The final query only consumes the block stack. No earlier hidden state depends
on these parameters, so frozen pre-attention captures remain valid after every
update. This adapter owns its weights separately from the client's head LoRA.
"""

import json

import mlx.core as mx
import numpy as np

from .train import Trainer, loss


def _vectors(base, width):
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    params = {}
    for name, key in [
        ("query", "model.llm.attn_res.output_query"),
        ("gain", "model.llm.norm.weight"),
    ]:
        path = (base / index[key]).resolve()
        if path.parent != base.resolve() or path.suffix != ".safetensors":
            raise ValueError("Expected a local Inkling shard")
        # MLX loads by path lazily. Only evaluate the selected small vector.
        value = mx.load(path)[key].astype(mx.float32)
        if value.shape != (width,) or not bool(mx.all(mx.isfinite(value))):
            raise ValueError(f"Invalid vector {key}")
        params[name] = value
    return params


class ResidualAdapter:
    """Pass features(prompts) to sft, rl or probabilities. Targets use menu order."""

    def __init__(self, client, *, fused_rl=False):
        if (
            client.encoder is None
            or client.choices is None
            or client.trainer is not None
        ):
            raise ValueError("Expected an untrained Inkling client with choices")
        self.client = client
        self.fused_rl = fused_rl
        base = client.encoder.base
        cfg = json.loads((base / "config.json").read_text())["text_config"]
        if not cfg["attn_res_normalize_values"]:
            raise ValueError("Expected normalized residual values")
        self.eps = cfg["rms_norm_eps"]
        self.blocks = 1 + len(
            range(0, cfg["num_hidden_layers"], cfg["n_layers_per_attn_res_block"])
        )
        self.params = _vectors(base, client.head.w.shape[1])
        self.identity = dict(
            kind="inkling-residual", identity=client.head.identity["identity"]
        )
        self.trainer = None

    def features(self, prompts):
        """Collect frozen [examples, residual blocks, hidden] states in one pass."""
        rows = [self.client.tokens(prompt) for prompt in prompts]
        if not rows or not all(rows):
            raise ValueError("Expected nonempty prompts")
        return np.concatenate(
            self.client.encoder.encode(
                [(ids, [len(ids)]) for ids in rows], residuals=True
            )
        )

    def _keys(self, states):
        states = np.asarray(states, dtype="f")
        if (
            states.ndim != 3
            or states.shape[1:] != (self.blocks, self.client.head.w.shape[1])
            or not len(states)
            or not np.isfinite(states).all()
        ):
            raise ValueError("Expected finite Inkling residual states")
        return mx.fast.rms_norm(mx.array(states), None, 1e-6)

    def _hidden(self, p, keys):
        scores = (keys @ p["query"][:, None]) * keys.shape[-1] ** -0.5
        mix = mx.softmax(scores, axis=-2).swapaxes(-1, -2) @ keys
        return mx.fast.rms_norm(mix[:, 0, :], p["gain"], self.eps)

    def hidden(self, states):
        """Return adapted final token features for a separate frozen-feature client."""
        p = self.params if self.trainer is None else self.trainer.p
        return np.array(self._output(p, self._keys(states)))

    def _output(self, p, keys):
        # Mirror the native BF16 residual output boundary before FP32 projection.
        return self._hidden(p, keys).astype(mx.bfloat16).astype(mx.float32)

    def _logits(self, p, keys):
        hidden = self._output(p, keys)
        head = self.client.head
        return head.cap * mx.tanh((hidden @ head.w.T) / head.cap)

    def probabilities(self, states):
        p = self.params if self.trainer is None else self.trainer.p
        return np.array(mx.softmax(self._logits(p, self._keys(states)), axis=-1))

    def objective(self, mode, p, keys, y):
        if mode == "rl" and self.fused_rl:
            from .metal import policy_loss_and_grad

            head = self.client.head
            raw = self._output(p, keys) @ head.w.T
            fixed = mx.stop_gradient(raw)
            value, grad = policy_loss_and_grad(fixed, y, head.cap)
            # The correction is zero in the forward pass. Its derivative w.r.t.
            # raw is the supplied VJP, so MLX only differentiates the adapter.
            return value + mx.sum((raw - fixed) * grad)
        return loss(self._logits(p, keys), y, mode)

    def _new(self, mode):
        if mode not in ("sft", "rl"):
            raise ValueError("Expected sft or rl")
        tr = Trainer(self, mode, self.client.lr)
        tr.meta.update(seed=self.client.seed)
        if mode == "rl" and self.fused_rl:
            tr.meta.update(fused_rl=True)
        return tr

    def _fit(self, mode, states, targets, steps, batch_size):
        keys = self._keys(states)
        n = len(keys)
        if batch_size is None:
            batch_size = n
        if any(type(i) is not int or i < 1 for i in (steps, batch_size)):
            raise ValueError("Expected positive steps and batch size")
        _, y = self.client.head.prepare(np.asarray(states)[:, 0, :], targets, mode)
        if self.trainer is None or self.trainer.mode != mode:
            if self.trainer is not None:
                self.params = dict(self.trainer.p)
            self.trainer = self._new(mode)
        tr = self.trainer
        for i, val in enumerate(tr.fit((keys, y), steps, batch_size, self.client.seed)):
            if i == 0:
                first = val
        return dict(
            mode=mode,
            backend="mlx",
            steps=tr.steps,
            examples=n,
            first_batch_loss=first,
            final_loss=tr.evaluate(keys, y),
        )

    def sft(self, states, targets, *, steps=1, batch_size=None):
        """Train with integer indices of the desired choices."""
        return self._fit("sft", states, targets, steps, batch_size)

    def rl(self, states, returns, *, steps=1, batch_size=None):
        """Train with fixed returns. Set fused_rl=True at construction to use
        the Metal loss and gradient for supported devices and menus.
        """
        return self._fit("rl", states, returns, steps, batch_size)

    def save(self, path):
        if self.trainer is None:
            raise ValueError("Train before saving")
        self.trainer.save(path)

    def load(self, path):
        _, meta = mx.load(str(path), return_metadata=True)
        tr = self._new(json.loads(meta["macfit"])["mode"])
        tr.restore(path)
        self.trainer = tr
        return self
