"""Frozen text features for Inkling. No network or chat template required."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

BASE = Path("models/Inkling-2-Mini-Base")


def fingerprint(base):
    """Portable content identity, memoized locally by file generation."""
    base = Path(base)
    files = sorted(
        f
        for f in base.iterdir()
        if f.suffix in (".safetensors", ".json") and f.is_file()
    )
    items = []
    for f in files:
        st = f.stat()
        items.append(
            (str(f.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
        )
    folder = Path.home() / ".cache/macfit/identities"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / hashlib.sha256(repr(items).encode()).hexdigest()
    if dest.exists():
        return dest.read_text()
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0")
        with f.open("rb") as src:
            h.update(hashlib.file_digest(src, "sha256").digest())
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        tmp.write(h.hexdigest().encode())
    os.replace(tmp.name, dest)
    return h.hexdigest()


def bf16_table(base, key):
    """Read-only map of an unquantized Inkling embedding or unembedding."""
    base = Path(base)
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shard = (base / index[key]).resolve()
    if shard.parent != base.resolve() or shard.suffix != ".safetensors":
        raise ValueError("Expected a local embedding shard")
    with shard.open("rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        if not 0 < header_size <= 100_000_000:
            raise ValueError("Invalid tensor header")
        spec = json.loads(f.read(header_size))[key]
        start, end = spec["data_offsets"]
        n, h = spec["shape"]
        if (
            spec["dtype"] != "BF16"
            or any(type(i) is not int for i in [n, h, start, end])
            or min(n, h) < 1
            or start < 0
            or end - start != 2 * n * h
            or end + 8 + header_size > os.fstat(f.fileno()).st_size
        ):
            raise ValueError("Expected dense BF16 rows")
        return np.memmap(
            f, dtype="<u2", mode="r", offset=8 + header_size + start, shape=(n, h)
        )


def selected_rows(table, ids):
    # BF16 is the upper half of IEEE float32. Widen without rounding.
    return (table[ids].astype(np.uint32) << 16).view(np.float32)


def _embedding_table(base, net):
    # Only bypass the native lookup for the unmodified dense BF16 table.
    weight = getattr(getattr(net, "embed_tokens", None), "weight", None)
    if weight is not None and weight.dtype == mx.bfloat16:
        try:
            table = bf16_table(base, "model.llm.embed.weight")
        except (FileNotFoundError, KeyError, ValueError):
            return None
        if table.shape == weight.shape:
            return table
    return None


class Encoder:
    def __init__(
        self, base=BASE, cache=".cache/macfit", limit_mb=256, *, batch_rows=1
    ):
        if type(batch_rows) is not int or not 1 <= batch_rows <= 64:
            raise ValueError("Expected batch_rows in 1..64")
        self.batch_rows = batch_rows
        self.base = Path(base)
        if not (self.base / "config.json").exists() or not list(
            self.base.glob("*.safetensors")
        ):
            raise FileNotFoundError(f"Missing local model in {base}")
        cfg = json.loads((self.base / "config.json").read_text())
        if cfg.get("model_type") != "inkling2_loop":
            raise ValueError("Only Inkling 2 is supported by this encoder")
        self.id = fingerprint(self.base)
        self.cache = Path(cache) / self.id
        self.cache.mkdir(exist_ok=True, parents=True)
        self.limit = limit_mb * 2**20
        self.lm = None
        self.hits = 0

    def load(self):
        if self.lm is None:
            from mlx_vlm.utils import load_model

            self.lm = load_model(self.base, lazy=True).language_model
            self.lm.eval()
        return self.lm

    def _stream(self, rows, *, residuals=False):
        """Visit layers in native order, retaining a bounded loop prefix."""
        import gc

        from .guard import check

        mx.set_cache_limit(192 << 20)
        check()
        self.lm = None
        net = self.load().model
        self.lm = None
        table = _embedding_table(self.base, net)
        # The native attention mask and convolutions operate per batch row.
        # Keep sequence lengths unchanged, with no padding or packed boundaries.
        buckets = {}
        for i, (ids, pos) in enumerate(rows):
            buckets.setdefault(pos[-1], []).append((i, ids, pos))
        batches = []
        for length, members in buckets.items():
            # Bound extra expert and attention workspace for long inputs.
            width = min(self.batch_rows, max(1, 512 // length))
            for start in range(0, len(members), width):
                group = members[start : start + width]
                tokens = [ids[:length] for _, ids, _ in group]
                if table is None:
                    x = net.embed(mx.array(tokens))
                else:
                    # Gather before moving to Metal, preserving the BF16 bits.
                    x = net.embed_norm(mx.array(table[tokens]).view(mx.bfloat16))
                mx.eval(x)
                batches.append(dict(x=x, rows=group, blocks=[], bank=None))
        del table
        net.embed_tokens = None
        last_visit = {index: i for i, index in enumerate(net.layer_indices)}
        retained = {}
        for visit, index in enumerate(net.layer_indices):
            if visit % 4 == 0:
                check()
            if index not in retained and net.layers[index] is None:
                del net
                gc.collect()
                net = self.load().model
                self.lm = None
                net.embed_tokens = None
            loop = net.loop
            layer = retained.pop(index, net.layers[index])
            for j, b in enumerate(batches):
                x, blocks = b["x"], b["blocks"]
                if index == loop.core_start:
                    if visit == index:
                        b["prefix"] = x, blocks.copy()
                    else:
                        pre, saved = b["prefix"]
                        stack = mx.stack([*blocks[len(saved) + 1 :], x], axis=-2)
                        b["bank"] = mx.fast.rms_norm(
                            stack.astype(mx.float32), None, 1e-6
                        )
                        del stack
                        x, blocks = pre, saved.copy()
                        b["blocks"] = blocks
                if index == loop.core_end:
                    b["bank"] = None
                    del b["prefix"]
                bank = b["bank"]
                msg = None
                if bank is not None:
                    q = net.message_queries[index - loop.core_start]
                    msg = (
                        mx.softmax(
                            (q @ bank.swapaxes(-1, -2)) * x.shape[-1] ** -0.5, axis=-1
                        )
                        @ bank
                    )
                b["x"] = layer(x, blocks, None, msg)
                # Overlap a bounded number of independent forwards with Python
                # dispatch. Start the next lazy layer read during this forward.
                mx.async_eval(b["x"])
                if j == 0 and visit + 1 < len(net.layer_indices):
                    following = net.layer_indices[visit + 1]
                    if following not in retained and mx.get_active_memory() < 4 << 30:
                        upcoming = net.layers[following]
                        if upcoming is not None:
                            mx.async_eval(upcoming.parameters())
                        del upcoming
                if (j + 1) % 4 == 0 or j + 1 == len(batches):
                    mx.eval(b["x"])
            net.layers[index] = None
            # Keep at least 3 GiB below the 7 GiB active-memory guard for
            # subsequent layers, attention workspace and loop messages.
            if mx.get_active_memory() > 4 << 30:
                retained.clear()
            elif visit < last_visit[index] and 0 <= index - loop.core_start < 4:
                retained[index] = layer
            del layer
        out = [None] * sum(map(len, buckets.values()))
        for b in batches:
            if residuals:
                h = mx.stack([*b["blocks"], b["x"]], axis=-2)
            else:
                h = net.final_input(b["blocks"], b["x"])
            for j, (i, _, pos) in enumerate(b["rows"]):
                selected = h[j, [p - 1 for p in pos]]
                if not residuals:
                    selected = net.norm(selected[:, 0, :]).astype(b["x"].dtype)
                out[i] = np.array(selected.astype(mx.float32))
        return out

    def features(self, ids, positions, *, reuse=True):
        return self.encode([(ids, positions)], reuse=reuse)[0]

    def encode(self, requests, *, reuse=True, residuals=False):
        """Return hidden states or pre-final residual stacks at positions p-1."""
        paths = []
        pending = {}
        results = {}
        config = json.loads((self.base / "config.json").read_text())["text_config"]
        vocab = config["vocab_size"]
        shape = (config.get("hidden_size", 2304),)
        version = "stream1" if self.batch_rows == 1 else f"batch1-{self.batch_rows}"
        if residuals:
            layers = config["num_hidden_layers"]
            stride = config["n_layers_per_attn_res_block"]
            shape = (len(range(0, layers, stride)) + 1, *shape)
            version += "-residuals"
        for ids, positions in requests:
            ids = list(map(int, ids))
            pos = list(map(int, positions))
            if (
                not pos
                or min(pos) < 1
                or max(pos) > len(ids)
                or len(ids) > 4096
                or pos != sorted(set(pos))
            ):
                raise ValueError(
                    "Expected unique sorted positions in 1..len(ids), max 4096 tokens"
                )
            if min(ids) < 0 or max(ids) >= vocab:
                raise ValueError("Invalid token ID")
            # Different MLX batch sizes may select different reduction kernels.
            key = hashlib.sha256(
                repr((version, ids[: pos[-1]], pos)).encode()
            ).hexdigest()
            path = self.cache / (key + ".npy")
            paths.append(path)
            if path in results or path in pending:
                continue
            if reuse and path.exists():
                a = np.load(path, allow_pickle=False)
                if (
                    a.shape != (len(pos), *shape)
                    or a.dtype != np.float32
                    or not np.isfinite(a).all()
                ):
                    raise ValueError(f"Invalid cached features {path}")
                results[path] = a
                self.hits += 1
            else:
                pending[path] = (ids, pos)
        # A fully cached request never writes and need not scan the cache.
        used = 0
        if pending and reuse:
            used = sum(p.stat().st_size for p in self.cache.glob("*.npy"))
        while pending:
            group = {}
            count = 0
            for path, (ids, pos) in pending.items():
                if count + pos[-1] > 4096:
                    break
                group[path] = (ids, pos)
                count += pos[-1]
            encoded = self._stream(group.values(), residuals=residuals)
            for path, z in zip(group, encoded, strict=True):
                results[path] = z
                del pending[path]
                if reuse and used + z.nbytes + 256 <= self.limit:
                    with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as f:
                        np.save(f, z)
                    os.replace(f.name, path)
                    used += path.stat().st_size
        return [results[k] for k in paths]

    def projection(self, choices=None):
        config = json.loads((self.base / "config.json").read_text())["text_config"]
        vocab = config["unpadded_vocab_size"]
        if choices is not None:
            if (
                len(set(choices)) != len(choices)
                or len(choices) < 2
                or min(choices) < 0
                or max(choices) >= vocab
            ):
                raise ValueError("Provide distinct legal single-token choices")
            key = hashlib.sha256(repr(list(choices)).encode()).hexdigest()
            path = self.cache / ("projection-" + key + ".npy")
            if path.exists():
                cached = np.load(path, allow_pickle=False)
                if (
                    cached.shape != (len(choices), config["hidden_size"])
                    or cached.dtype != np.float32
                    or not np.isfinite(cached).all()
                ):
                    raise ValueError("Invalid projection cache")
                return mx.array(cached)
            try:
                table = bf16_table(self.base, "model.llm.unembed.weight")
                if table.shape != (config["vocab_size"], config["hidden_size"]):
                    raise ValueError("Unexpected projection shape")
                w = mx.array(selected_rows(table, list(choices)))
            except (FileNotFoundError, KeyError, ValueError):
                w = self.load().lm_head.weight[mx.array(choices)].astype(mx.float32)
            if (
                sum(p.stat().st_size for p in self.cache.glob("*.npy"))
                + w.size * 4
                + 256
                <= self.limit
            ):
                with tempfile.NamedTemporaryFile(
                    dir=self.cache, delete=False
                ) as output:
                    np.save(output, np.array(w))
                os.replace(output.name, path)
        else:
            w = self.load().lm_head.weight[:vocab]
        mx.eval(w)
        self.lm = None
        return w
