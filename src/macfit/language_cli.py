"""Offline training and generation for local MLX-LM models."""

import json
from pathlib import Path

import numpy as np

from .language import Datum, TrainingClient


def commands(sub):
    train = sub.add_parser(
        "train", help="Train transformer LoRA adapters on completion JSONL"
    )
    train.add_argument("data", type=Path)
    train.add_argument("--model", required=True, type=Path)
    train.add_argument("--out", required=True, type=Path, help="New run directory")
    train.add_argument("--validation", type=Path)
    train.add_argument("--choices", nargs="+")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--rank", type=int, default=8)
    train.add_argument("--layers", type=int, default=2)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--seed", type=int, default=0)
    generate = sub.add_parser(
        "generate", help="Generate text from a transformer checkpoint"
    )
    generate.add_argument("state", type=Path)
    generate.add_argument("--model", required=True, type=Path)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--max-tokens", type=int, default=32)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--seed", type=int, default=0)


def _read(path):
    data = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("prompt"), str)
            or not isinstance(row.get("answer"), str)
        ):
            raise ValueError(f"{path}:{i} expected prompt and answer strings")
        data.append(Datum(row["prompt"], row["answer"], row.get("weights")))
    if not data:
        raise ValueError(f"No examples in {path}")
    return data


def run(a):
    if a.command == "generate":
        c = TrainingClient.restore(a.model, a.state)
        print(
            json.dumps(
                c.sample(
                    a.prompt,
                    max_tokens=a.max_tokens,
                    temperature=a.temperature,
                    seed=a.seed,
                ),
                ensure_ascii=False,
            )
        )
        return
    if min(a.batch_size, a.epochs) < 1:
        raise ValueError("Expected positive batch size and epoch count")
    if a.out.exists():
        raise FileExistsError(a.out)
    train = _read(a.data)
    val = _read(a.validation) if a.validation else []
    if {d.prompt for d in train} & {d.prompt for d in val}:
        raise ValueError("Validation prompts overlap the training data")
    c = TrainingClient(
        a.model, choices=a.choices, layers=a.layers, rank=a.rank, seed=a.seed, lr=a.lr
    )
    a.out.mkdir(parents=True)
    # Cache only frozen activations. Oversized datasets stream the remaining batches.
    cached = {}
    remaining = 256 << 20

    def batches(rows, order):
        nonlocal remaining
        for start in order:
            key = id(rows), start
            if key in cached:
                yield cached[key]
                continue
            b = c.prepare(rows[start : start + a.batch_size])
            size = sum(t.nbytes for t in (b.hidden, b.positions, b.labels, b.weights))
            if a.epochs > 1 and size <= remaining:
                cached[key] = b
                remaining -= size
            yield b

    def epoch(rows, train_mode, e):
        starts = list(range(0, len(rows), a.batch_size))
        if train_mode:
            np.random.default_rng([a.seed, e]).shuffle(starts)
        total = mass = 0.0
        for batch in batches(rows, starts):
            r = c.forward_backward(batch) if train_mode else c.forward(batch)
            total += r["mass"] * r["loss"]
            mass += r["mass"]
            if train_mode:
                c.optim_step()
        return total / mass

    history = []
    best = float("inf")
    selected = 0
    if val:
        best = epoch(val, False, 0)
        history.append(dict(epoch=0, validation=best))
        c.save_state(a.out / "best.safetensors")
    for e in range(1, a.epochs + 1):
        loss = epoch(train, True, e)
        score = epoch(val, False, e) if val else None
        row = dict(epoch=e, training=loss, validation=score, steps=c.steps)
        history.append(row)
        c.save_state(a.out / "last.safetensors")
        if score is None or score < best:
            selected = e
            if val:
                best = score
                c.save_state(a.out / "best.safetensors")
        print(json.dumps(row), flush=True)
    if val:
        c.load_state(a.out / "best.safetensors")
    c.export(a.out / "adapter")
    report = dict(
        selected_epoch=selected,
        train_rows=len(train),
        validation_rows=len(val),
        history=history,
    )
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(selected_epoch=selected, adapter=str(a.out / "adapter"))))
