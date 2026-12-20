import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .client import Client
from .guard import check


def demo():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(16, 32)).astype("f")
    w = rng.normal(0, 0.02, (2, 32)).astype("f")
    labels = np.arange(len(x)) % 2
    client = Client.from_features(w, lr=0.005)
    print(json.dumps(client.sft(x, labels, steps=50)))
    print(json.dumps(client.rl(x, np.eye(2)[labels], steps=50)))
    print(
        "Mean probability of rewarded choice:",
        float(client.probabilities(x)[np.arange(len(x)), labels].mean()),
    )


def main():
    parser = argparse.ArgumentParser(description="Local Apple Silicon post-training")
    sub = parser.add_subparsers(dest="command", required=True)
    from . import language_cli

    language_cli.commands(sub)
    sub.add_parser("demo", help="Offline feature-based smoke test")
    q = sub.add_parser("predict", help="Score the next token or constrained action")
    q.add_argument("checkpoint", type=Path)
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--prompt", required=True)
    q.add_argument("--cache", type=Path)
    b = sub.add_parser(
        "bench", help="Compare the same masked objective on two backends"
    )
    b.add_argument("--data", type=Path, help="NPZ of features, rewards and token IDs")
    b.add_argument("--model", type=Path)
    b.add_argument("--out", type=Path)
    for mode in ["rl", "sft"]:
        p = sub.add_parser(mode)
        p.add_argument("data", type=Path)
        p.add_argument("--model", type=Path, required=True)
        p.add_argument("--choices", nargs="+", required=mode == "rl")
        p.add_argument("--steps", type=int, default=10)
        p.add_argument("--batch-size", type=int)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--lr", type=float, default=0.0005)
        p.add_argument("--rank", type=int, default=4)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--cache", type=Path)
        p.add_argument(
            "--batch-rows",
            type=int,
            default=1,
            help="Inkling rows per encoder batch (1 to 64)",
        )
        p.add_argument("--resume", action="store_true")
        p.add_argument("--init", type=Path, help="Continue from another stage")
    a = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("MACFIT_SECONDS", "3600")
    if a.command in ("train", "generate"):
        return language_cli.run(a)
    if a.command == "predict":
        import mlx.core as mx
        from tokenizers import Tokenizer

        _, metadata = mx.load(str(a.checkpoint), return_metadata=True)
        params = json.loads(metadata["macfit"])
        tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
        columns = params["model"]["identity"][1]
        choices = [tok.decode([k]) for k in columns] if columns else None
        client = Client(
            a.model,
            choices,
            rank=params["model"]["rank"],
            lr=params["lr"],
            seed=params["seed"],
            cache=a.cache,
            batch_rows=(params["model"]["identity"][2:] or [1])[0],
        ).load(a.checkpoint)
        values = client.probabilities([a.prompt])[0]
        order = np.argsort(-values)[:10]
        print(
            json.dumps(
                [
                    dict(
                        token=choices[i] if choices else tok.decode([int(i)]),
                        probability=float(values[i]),
                    )
                    for i in order
                ],
                indent=2,
            )
        )
        return
    if a.command == "demo":
        return demo()
    if a.command == "bench":
        from .bench import bench

        if bool(a.data) != bool(a.model):
            parser.error("Pass --data and --model together")
        result = bench(a.model, a.data)
        if a.out:
            a.out.write_text(json.dumps(result, indent=2))
        return
    if (
        a.steps < 1
        or not 1 <= a.rank <= 256
        or a.seed < 0
        or (a.batch_size is not None and a.batch_size < 1)
    ):
        parser.error("Invalid training options")
    if a.out.suffix != ".safetensors":
        parser.error("Use a .safetensors output file")
    if a.resume and a.init:
        parser.error("Use either --resume or --init")
    data = a.data.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    key = "answer" if a.command == "sft" else "returns"
    if not rows or not all(
        isinstance(row.get("prompt"), str) and key in row for row in rows
    ):
        parser.error("Expected JSONL with prompt and " + key)
    if a.command == "rl" and np.asarray([r[key] for r in rows]).shape != (
        len(rows),
        len(a.choices),
    ):
        parser.error("One return per choice required")
    if (
        a.command == "sft"
        and a.choices
        and any(row[key] not in a.choices for row in rows)
    ):
        parser.error("Answer outside choices")
    if a.out.exists() != a.resume:
        parser.error("Use --resume for an existing output or choose a fresh path")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    import fcntl

    with a.out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.out.exists() != a.resume:
            parser.error("Output changed while starting")
        manifest = a.out.with_suffix(".json")
        spec = dict(
            data=hashlib.sha256(data).hexdigest(),
            mode=a.command,
            choices=a.choices,
            rank=a.rank,
            seed=a.seed,
            lr=a.lr,
            batch_size=a.batch_size,
        )
        if a.resume and json.loads(manifest.read_text())["config"] != spec:
            parser.error("Resume data/config mismatch")
        check()
        client = Client(
            a.model,
            a.choices,
            rank=a.rank,
            lr=a.lr,
            seed=a.seed,
            cache=a.cache,
            batch_rows=a.batch_rows,
        )
        if a.resume or a.init:
            client.load(a.out if a.resume else a.init)

        def write(record):
            tmp = manifest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(record, indent=2))
            os.replace(tmp, manifest)

        if not a.resume:
            write(dict(config=spec, status="running"))
        result = getattr(client, a.command)(
            [r["prompt"] for r in rows],
            [r[key] for r in rows],
            steps=a.steps,
            batch_size=a.batch_size,
            checkpoint=a.out,
        )
        record = dict(
            config=spec, model=client.encoder.id, result=result, guard=check()
        )
        write(record)
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
