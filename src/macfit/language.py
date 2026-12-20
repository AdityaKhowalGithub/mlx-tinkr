"""Local transformer LoRA sessions. MLX-LM is only needed at construction."""

import json
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .guard import check, tick
from .inkling import fingerprint
from .train import atomic
from .policy import Rollout, policy_loss


@dataclass(frozen=True, repr=False)
class Datum:
    """One causal example. Supply text or exact token IDs on each side."""

    prompt: str | list[int]
    completion: str | list[int]
    weights: list[float] | None = None
    logprobs: list[float] | None = None


@dataclass(frozen=True, repr=False)
class _Batch:
    owner: object
    hidden: mx.array
    positions: mx.array
    labels: mx.array
    weights: mx.array
    lengths: tuple
    mode: str
    mass: float
    old: mx.array | None
    revision: object


def _finite(arrays):
    return mx.all(mx.stack([mx.all(mx.isfinite(a)) for a in arrays]))


@mx.compile
def _adam(p, m, v, grad, mass, limit, lr, bias1, bias2):
    g = {k: t / mass for k, t in grad.items()}
    norm = mx.sqrt(sum(mx.sum(t * t) for t in g.values()))
    factor = mx.minimum(1.0, limit / mx.maximum(norm, 1e-30))
    g = {k: t * factor for k, t in g.items()}
    m = {k: 0.9 * m[k] + 0.1 * t for k, t in g.items()}
    v = {k: 0.999 * v[k] + 0.001 * t * t for k, t in g.items()}
    p = {
        k: t - lr * (m[k] / bias1) / (mx.sqrt(v[k] / bias2) + 1e-6)
        for k, t in p.items()
    }
    return p, m, v, norm, _finite([norm, *p.values(), *m.values(), *v.values()])


class TrainingClient:
    """A synchronous, single-owner training session for local Llama and Qwen2."""

    def __init__(
        self,
        model,
        *,
        choices=None,
        layers=2,
        rank=8,
        scale=2.0,
        lr=0.001,
        seed=0,
        clip=1.0,
    ):
        from tokenizers import Tokenizer
        from mlx_lm.utils import load_model
        from mlx_lm.tuner.utils import linear_to_lora_layers
        from mlx_lm.models.base import create_attention_mask

        check()
        path = Path(model)
        config = json.loads((path / "config.json").read_text())
        if (
            config.get("model_type") not in ("llama", "qwen2")
            or any(k != "full_attention" for k in (config.get("layer_types") or []))
            or config.get("use_sliding_window")
        ):
            raise ValueError(
                "Expected full-attention Llama or Qwen2. Use Client for Inkling."
            )
        if (
            type(layers) is not int
            or not 1 <= layers <= config["num_hidden_layers"]
            or type(rank) is not int
            or not 1 <= rank <= 256
            or type(seed) is not int
            or seed < 0
            or any(
                not math.isfinite(t)
                or not 0 < t <= np.finfo("f").max
                or np.float32(t) == 0
                for t in (scale, clip, lr)
            )
        ):
            raise ValueError("Invalid LoRA or optimizer configuration")
        info = mx.device_info()
        budget = min(7 << 30, int(info["max_recommended_working_set_size"] * 0.7))
        size = sum(f.stat().st_size for f in path.glob("model*.safetensors"))
        if not size or size + mx.get_active_memory() + (512 << 20) > budget:
            raise ValueError(
                "Missing weights or model exceeds the resident training budget"
            )
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.context = min(config.get("max_position_embeddings") or 4096, 4096)
        self.vocab = config["vocab_size"]
        eos = config.get("eos_token_id")
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self._mask = create_attention_mask
        self._owner = object()
        self._revision = object()
        self._model, _ = load_model(path, lazy=True)
        self._model.freeze()
        self._split = len(self._model.layers) - layers
        options = dict(
            rank=rank,
            scale=float(scale),
            dropout=0.0,
            keys=["self_attn.q_proj", "self_attn.v_proj"],
        )
        self._adapter = dict(
            num_layers=layers, lora_parameters=options, fine_tune_type="lora"
        )
        linear_to_lora_layers(self._model, layers, options)
        self._model.eval()
        params = self._params()
        if len(params) != 4 * layers or any(
            not k.endswith((".lora_a", ".lora_b")) for k in params
        ):
            raise ValueError("Unexpected trainable tensors")
        rng = np.random.default_rng(seed)
        for k, t in params.items():
            if k.endswith(".lora_a"):
                bound = t.shape[0] ** -0.5
                params[k] = mx.array(rng.uniform(-bound, bound, t.shape).astype("f"))
        self._model.update(tree_unflatten(list(params.items())))
        self._m = {k: mx.zeros_like(t) for k, t in params.items()}
        self._v = dict(self._m)
        self.lr = float(lr)
        self.clip = float(clip)
        self._meta = dict(
            kind="transformer-lora-1",
            base=fingerprint(path),
            adapter=self._adapter,
            lr=self.lr,
            clip=self.clip,
        )
        self.choices = None
        if choices is not None:
            labels = list(choices)
            if len(labels) < 2 or not all(isinstance(t, str) for t in labels):
                raise ValueError("Expected at least two single-token strings")
            ids = [self._tokens(t) for t in labels]
            if any(len(row) != 1 for row in ids) or len(
                set(row[0] for row in ids)
            ) != len(labels):
                raise ValueError("Expected distinct single-token choices")
            self.choices = tuple(labels)
            self._ids = [row[0] for row in ids]
            self._meta["choices"] = labels
            # This projection stays frozen, including when embeddings are tied.
            head = (
                self._model.model.embed_tokens
                if self._model.args.tie_word_embeddings
                else self._model.lm_head
            )
            index = mx.array(self._ids)
            w = head.weight[index]
            if hasattr(head, "scales"):
                biases = head.get("biases")
                w = mx.dequantize(
                    w,
                    head.scales[index],
                    None if biases is None else biases[index],
                    group_size=head.group_size,
                    bits=head.bits,
                    mode=head.mode,
                )
            if "bias" in head:
                raise ValueError("Expected bias-free LM projection")
            self._rows = w.astype(mx.float32)
            mx.eval(self._rows)
        self.steps = 0
        self.zero_grad()
        self._gradient = nn.value_and_grad(self._model, self._objective)
        mx.eval(self._model.parameters())
        check()

    def _params(self):
        return dict(tree_flatten(self._model.trainable_parameters()))

    def _tokens(self, part):
        ids = (
            self.tokenizer.encode(part, add_special_tokens=False).ids
            if isinstance(part, str)
            else list(part)
        )
        if not ids or any(type(t) is not int or not 0 <= t < self.vocab for t in ids):
            raise ValueError("Expected nonempty text or valid token IDs")
        return ids

    def prepare(self, data, *, loss_fn="cross_entropy"):
        """Run frozen layers once. Reuse the result only for fixed training examples."""
        tick()
        if loss_fn not in ("cross_entropy", "reinforce", "ppo", "importance_sampling"):
            raise ValueError("Unknown loss function")
        rows = []
        labels = []
        weights = []
        lengths = []
        old = []
        for d in data:
            p, y = self._tokens(d.prompt), self._tokens(d.completion)
            if self.choices is not None:
                if len(y) != 1 or y[0] not in self._ids:
                    raise ValueError("Expected a single legal action")
                y = [self._ids.index(y[0])]
            if len(p) + len(y) > self.context:
                raise ValueError("Sequence too long. Split the example.")
            if loss_fn in ("ppo", "importance_sampling"):
                lp = np.asarray(d.logprobs, dtype="f")
                if lp.shape != (len(y),) or not np.isfinite(lp).all() or (lp > 0).any():
                    raise ValueError(
                        "Expected one finite nonpositive behavior log probability per token"
                    )
                old.extend(lp)
            elif d.logprobs is not None:
                raise ValueError(
                    "Behavior log probabilities require PPO or importance sampling"
                )
            if loss_fn != "cross_entropy" and d.weights is None:
                raise ValueError("Supply per-token advantages")
            w = (
                np.ones(len(y), "f")
                if d.weights is None
                else np.asarray(d.weights, dtype="f")
            )
            if (
                w.shape != (len(y),)
                or not np.isfinite(w).all()
                or (loss_fn == "cross_entropy" and (w < 0).any())
            ):
                raise ValueError("Invalid completion weights")
            rows.append(p + y[:-1])
            lengths.append(len(y))
            labels.extend(y)
            weights.extend(w)
        mass = (
            float(np.sum(weights, dtype=float))
            if loss_fn == "cross_entropy"
            else float(len(labels))
        )
        if not 0 < mass <= np.finfo("f").max:
            raise ValueError("Expected a batch with positive normalization mass")
        # On Metal, short GQA inputs can select an inference-only vector
        # kernel with no attention VJP. Right padding keeps earlier causal
        # positions unchanged and selects the full attention kernel.
        width = max(min(16, self.context), max(map(len, rows)))
        if (
            width * len(rows) > 4096
            or len(labels) * (len(self.choices) if self.choices else self.vocab)
            > 64_000_000
        ):
            raise ValueError(
                "Split the batch across forward_backward calls before optim_step"
            )
        tokens = np.zeros((len(rows), width), dtype=np.int32)
        positions = []
        for i, (row, k) in enumerate(zip(rows, lengths)):
            tokens[i, : len(row)] = row
            end = i * width + len(row)
            positions.extend(range(end - k, end))
        net = self._model.model
        h = net.embed_tokens(mx.array(tokens))
        mask = self._mask(h)
        for layer in net.layers[: self._split]:
            h = layer(h, mask)
        mx.eval(h)
        return _Batch(
            self._owner,
            h,
            mx.array(positions),
            mx.array(labels),
            mx.array(np.asarray(weights, dtype="f")),
            tuple(lengths),
            loss_fn,
            mass,
            mx.array(np.asarray(old, dtype="f")) if old else None,
            self._revision,
        )

    def _scores(self, b):
        net = self._model.model
        h = b.hidden
        mask = self._mask(h)
        for layer in net.layers[self._split :]:
            h = layer(h, mask)
        return self._project(net.norm(h.reshape(-1, h.shape[-1])[b.positions]))

    def _project(self, selected):
        net = self._model.model
        if self.choices is not None:
            return selected.astype(mx.float32) @ self._rows.T
        return (
            net.embed_tokens.as_linear(selected)
            if self._model.args.tie_word_embeddings
            else self._model.lm_head(selected)
        )

    def prepare_returns(self, prompts, returns):
        """Freeze prompt prefixes and center complete per-action outcomes for RL."""
        if self.choices is None:
            raise ValueError("Set choices before training with action returns")
        prompts = list(prompts)
        y = np.asarray(returns, dtype=np.float64)
        if y.shape != (len(prompts), len(self.choices)) or not prompts:
            raise ValueError("Expected one return per prompt and choice")
        with np.errstate(over="ignore", invalid="ignore"):
            centered = (y - y.mean(axis=1, keepdims=True)).astype("f")
        if not np.isfinite(centered).all():
            raise ValueError("Expected finite centered returns")
        b = self.prepare([Datum(p, self.choices[0]) for p in prompts])
        return replace(b, mode="expected_return", weights=mx.array(centered))

    def probabilities(self, prompts):
        """Conditional probabilities in menu order for a finite-choice model."""
        if self.choices is None:
            raise ValueError("Set choices when constructing the client")
        if isinstance(prompts, _Batch):
            if prompts.owner is not self._owner:
                raise ValueError("Batch belongs to another client")
            b = prompts
        else:
            b = self.prepare([Datum(p, self.choices[0]) for p in prompts])
        p = mx.softmax(self._scores(b), axis=-1)
        if not bool(mx.all(mx.isfinite(p))):
            raise FloatingPointError("Nonfinite probabilities")
        return np.array(p)

    def rollout(self, prompts, *, seed):
        """Batched on-policy menu sampling with one pass through frozen layers."""
        if self.choices is None:
            raise ValueError("Use sample for unrestricted text")
        b = self.prepare([Datum(p, self.choices[0]) for p in prompts])
        lp = nn.log_softmax(self._scores(b), axis=-1)
        ids = mx.random.categorical(lp, key=mx.random.key(seed))
        old = mx.take_along_axis(lp, ids[:, None], axis=1)[:, 0]
        mx.eval(old, ids)
        if not bool(mx.all(mx.isfinite(old))):
            raise FloatingPointError("Invalid rollout probabilities")
        return Rollout(
            tuple(self.choices[i] for i in ids.tolist()),
            tuple(old.tolist()),
            replace(b, labels=ids, old=old),
        )

    def _objective(self, b, custom=None):
        scores = self._scores(b)
        if b.mode == "menu_custom":
            result = custom(scores)
            if not isinstance(result, mx.array) or result.shape != ():
                raise ValueError("Expected a scalar menu loss")
            return result, scores
        nll = nn.losses.cross_entropy(
            scores.astype(mx.float32), b.labels, reduction="none"
        )
        if custom is not None:
            ends = np.cumsum(b.lengths)[:-1].tolist()
            result = custom(mx.split(-nll, ends) if ends else [-nll])
            if not isinstance(result, mx.array) or result.shape != ():
                raise ValueError("Custom loss must return a scalar MLX array")
            return result, -nll
        if b.mode == "expected_return":
            return -mx.sum(mx.softmax(scores, axis=-1) * b.weights), -nll
        if b.mode == "cross_entropy":
            return mx.sum(nll * b.weights), -nll
        return policy_loss(-nll, b.weights, b.old, b.mode), -nll

    def _run(self, data, loss_fn, backward, custom=None):
        tick()
        b = (
            data
            if isinstance(data, _Batch)
            else self.prepare(data, loss_fn=loss_fn or "cross_entropy")
        )
        if b.owner is not self._owner or (loss_fn is not None and b.mode != loss_fn):
            raise ValueError("Incompatible prepared batch")
        if backward:
            if b.mode == "reinforce" and b.revision is not self._revision:
                raise ValueError("REINFORCE requires fresh on-policy samples")
            if self._mode is not None and b.mode != self._mode:
                raise ValueError(
                    "Finish or discard the pending update before switching losses"
                )
            (loss, lp), tree = self._gradient(b, custom)
            grad = {
                k: g.astype(mx.float32) + self._grad.get(k, 0.0)
                for k, g in tree_flatten(tree)
            }
            ok = _finite([loss, lp, *grad.values()])
            mx.eval(loss, lp, grad, ok)
            if not bool(ok):
                raise FloatingPointError("Rejected nonfinite gradient")
            self._grad = grad
            self._mass += b.mass
            self._mode = b.mode
        else:
            loss, lp = self._objective(b)
            if not bool(_finite([loss, lp])):
                raise FloatingPointError("Rejected nonfinite log probabilities")
        if b.mode == "menu_custom":
            return dict(loss=float(loss) / b.mass, mass=b.mass)
        values = lp.tolist()
        offset = 0
        logprobs = []
        for k in b.lengths:
            logprobs.append(values[offset : offset + k])
            offset += k
        return dict(
            loss=float(loss) / b.mass, logprobs=logprobs, tokens=offset, mass=b.mass
        )

    def forward(self, data, *, loss_fn=None):
        return self._run(data, loss_fn, False)

    def forward_backward(self, data, *, loss_fn=None):
        return self._run(data, loss_fn, True)

    def forward_backward_custom(self, data, loss_fn, *, normalizer=1.0):
        """Differentiate a scalar MLX sum over a list of per-example token logprobs."""
        if (
            not callable(loss_fn)
            or not math.isfinite(normalizer)
            or not 0 < normalizer <= np.finfo("f").max
        ):
            raise ValueError("Expected a callable and a positive normalization mass")
        b = data if isinstance(data, _Batch) else self.prepare(data)
        if b.mode != "cross_entropy" or not bool(mx.all(b.weights == 1)):
            raise ValueError("Apply custom weights inside the loss function")
        return self._run(
            replace(b, mode="custom", mass=float(normalizer)),
            None,
            True,
            custom=loss_fn,
        )

    def forward_backward_menu(self, batch, loss_fn, *, normalizer):
        """Differentiate a scalar sum over [prompt, choice] logits."""
        if (
            self.choices is None
            or not isinstance(batch, _Batch)
            or batch.mode != "cross_entropy"
            or not callable(loss_fn)
            or not 0 < normalizer <= np.finfo("f").max
            or not bool(mx.all(batch.weights == 1))
        ):
            raise ValueError("Expected an unweighted menu batch and positive mass")
        return self._run(
            replace(batch, mode="menu_custom", mass=float(normalizer)),
            None,
            True,
            custom=loss_fn,
        )

    def zero_grad(self):
        self._grad = {}
        self._mass = 0.0
        self._mode = None

    def optim_step(self):
        """Commit one globally normalized, norm-clipped Adam update."""
        tick()
        if not self._grad:
            raise ValueError("Call forward_backward first")
        t = self.steps + 1
        args = [
            mx.array(v, dtype=mx.float32)
            for v in (self._mass, self.clip, self.lr, 1 - 0.9**t, 1 - 0.999**t)
        ]
        p, m, v, norm, ok = _adam(self._params(), self._m, self._v, self._grad, *args)
        mx.eval(p, m, v, norm, ok)
        if not bool(ok):
            raise FloatingPointError("Rejected nonfinite Adam state")
        self._model.update(tree_unflatten(list(p.items())))
        self._m, self._v, self.steps = m, v, t
        self._revision = object()
        self.zero_grad()
        return dict(steps=t, grad_norm=float(norm))

    def sample(self, prompt, *, max_tokens=32, temperature=0.0, seed=0):
        """Generate from current weights, returning raw policy log probabilities."""
        from mlx_lm.generate import generate_step

        ids = self._tokens(prompt)
        if (
            type(max_tokens) is not int
            or max_tokens < 1
            or len(ids) + (1 if self.choices else max_tokens) > self.context
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("Invalid generation limits")
        key = mx.random.key(seed)

        def sampler(lp):
            nonlocal key
            if not temperature:
                return mx.argmax(lp, axis=-1)
            key, k = mx.random.split(key)
            return mx.random.categorical(lp.astype(mx.float32) / temperature, key=k)

        if self.choices is not None:
            b = self.prepare([Datum(ids, self.choices[0])])
            lp = nn.log_softmax(self._scores(b), axis=-1)
            i = int(sampler(lp).item())
            return dict(
                text=self.choices[i], tokens=[self._ids[i]], logprobs=[float(lp[0, i])]
            )
        tokens = []
        logprobs = []
        tick()
        for token, lp in generate_step(
            mx.array(ids),
            self._model,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=[lambda ids, z: z.astype(mx.float32)],
        ):
            tokens.append(token)
            logprobs.append(float(lp[token]))
            if token in self.eos:
                break
            if len(tokens) % 32 == 0:
                tick()
        return dict(
            text=self.tokenizer.decode(tokens), tokens=tokens, logprobs=logprobs
        )

    def sample_many(self, prompts, *, max_tokens=32, temperature=0.0, seed=0):
        """Generate in parallel, preserving input order and raw policy logprobs.

        Row i uses seed + i even when length bucketing reorders the prompts.
        Equal-length rows share a batched KV cache without padding.
        """
        if (
            type(max_tokens) is not int
            or max_tokens < 1
            or not math.isfinite(temperature)
            or temperature < 0
            or type(seed) is not int
            or seed < 0
            or isinstance(prompts, str)
        ):
            raise ValueError("Invalid generation arguments")
        steps = 1 if self.choices else max_tokens
        groups = {}
        for i, prompt in enumerate(prompts):
            ids = self._tokens(prompt)
            if len(ids) + steps > self.context:
                raise ValueError("Sequence too long for generation")
            groups.setdefault(len(ids), []).append((i, ids))
        results = [None] * sum(map(len, groups.values()))
        for length, group in groups.items():
            # MLX-LM KVCache allocates in 256-token blocks. Bound the whole
            # group including reserved space, not just its prompt tokens.
            reserved = 256 * math.ceil((length + steps - 1) / 256)
            size = 4096 // reserved
            for start in range(0, len(group), size):
                rows = group[start : start + size]
                batch = self._generate_group(rows, steps, temperature, seed)
                for (i, _), result in zip(rows, batch, strict=True):
                    results[i] = result
        return results

    def _generate_group(self, rows, steps, temperature, seed):
        from mlx_lm.models.cache import make_prompt_cache

        def draw(lp, key):
            key, subkey = mx.random.split(key)
            return key, mx.random.categorical(lp / temperature, key=subkey)

        inputs = mx.array([ids for _, ids in rows])
        if temperature:
            keys = [mx.random.key(seed + i) for i, _ in rows]
        cache = make_prompt_cache(self._model) if steps > 1 else None
        results = [dict(tokens=[], logprobs=[]) for _ in rows]
        done = set()
        for step in range(steps):
            if step % 32 == 0:
                tick()
            h = self._model.model(inputs, cache=cache)
            scores = self._project(h[:, -1, :]).astype(mx.float32)
            lp = nn.log_softmax(scores, axis=-1)
            if temperature:
                # The categorical sampler uses different algorithms by input
                # shape. Preserve the serial [1, vocab] shape for each draw.
                keys, draws = zip(
                    *(draw(lp[i : i + 1], key) for i, key in enumerate(keys))
                )
                ids = mx.concatenate(draws)
            else:
                ids = mx.argmax(lp, axis=-1)
            inputs = ids[:, None]
            selected = mx.take_along_axis(lp, inputs, axis=1)[:, 0]
            mx.eval(ids, selected)
            for i, (token, value) in enumerate(zip(ids.tolist(), selected.tolist())):
                if i in done:
                    continue
                if not math.isfinite(value):
                    raise FloatingPointError("Nonfinite token probability")
                row = results[i]
                row["logprobs"].append(value)
                if self.choices:
                    row["text"] = self.choices[token]
                    token = self._ids[token]
                row["tokens"].append(token)
                if token in self.eos:
                    done.add(i)
            if len(done) == len(rows):
                break
        if not self.choices:
            for row in results:
                row["text"] = self.tokenizer.decode(row["tokens"])
        return results

    def _boundary(self):
        if self._grad:
            raise ValueError(
                "Call optim_step or zero_grad before checkpoint operations"
            )

    def save_state(self, path, *, context=None):
        self._boundary()
        state = {
            prefix + "." + k: t
            for prefix, d in [("p", self._params()), ("m", self._m), ("v", self._v)]
            for k, t in d.items()
        }
        meta = dict(self._meta, steps=self.steps)
        if context is not None:
            meta["context"] = context
        atomic(path, state, meta)

    @classmethod
    def restore(cls, model, path):
        """Reconstruct a session with the checkpoint's optimizer and LoRA settings."""
        _, metadata = mx.load(str(path), return_metadata=True)
        meta = json.loads(metadata["macfit"])
        if meta.get("kind") != "transformer-lora-1":
            raise ValueError("Expected a transformer training checkpoint")
        config = meta["adapter"]
        params = config["lora_parameters"]
        return cls(
            model,
            choices=meta.get("choices"),
            layers=config["num_layers"],
            rank=params["rank"],
            scale=params["scale"],
            lr=meta["lr"],
            clip=meta["clip"],
        ).load_state(path)

    def load_state(self, path, *, context=None):
        self._boundary()
        state, metadata = mx.load(str(path), return_metadata=True)
        meta = json.loads(metadata["macfit"])
        if meta.pop("context", None) != context:
            raise ValueError("Checkpoint context mismatch")
        t = meta.pop("steps")
        if meta != self._meta or type(t) is not int or not 0 <= t < 2**31:
            raise ValueError("Incompatible training state")
        params = self._params()
        if set(state) != {prefix + "." + k for prefix in "pmv" for k in params}:
            raise ValueError("Missing or extra tensors")
        p, m, v = ({k: state[prefix + "." + k] for k in params} for prefix in "pmv")
        if (
            any(
                d[k].shape != a.shape or d[k].dtype != a.dtype
                for d in (p, m, v)
                for k, a in params.items()
            )
            or not bool(_finite(state.values()))
            or any(bool(mx.any(a < 0)) for a in v.values())
        ):
            raise ValueError("Invalid checkpoint tensors")
        self._model.update(tree_unflatten(list(p.items())))
        self._m, self._v, self.steps = m, v, t
        self._revision = object()
        return self

    def export(self, directory):
        """Create an MLX-LM adapter directory for inference without Adam state."""
        self._boundary()
        dest = Path(directory)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            folder = Path(tmp)
            mx.save_safetensors(str(folder / "adapters.safetensors"), self._params())
            (folder / "adapter_config.json").write_text(
                json.dumps(self._adapter, indent=2)
            )
            if self.choices:
                (folder / "macfit_choices.json").write_text(json.dumps(self.choices))
            folder.rename(dest)
