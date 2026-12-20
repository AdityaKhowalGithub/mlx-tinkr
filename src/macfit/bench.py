"""Compare synchronized optimizer updates with identical initial states and data."""

import json
import statistics
import time

import mlx.core as mx
import numpy as np

from .guard import check
from .inkling import Encoder
from .small import SmallBatch
from .train import Head, Trainer, loss


def bench(model=None, data=None):
    check()
    mx.set_cache_limit(192 << 20)
    if data:
        with np.load(data) as f:
            x = mx.array(f["features"].astype("f"))
            y = mx.array(f["returns"].astype("f"))
            col = mx.array(f["columns"].astype("i"))
        w = Encoder(model).projection().astype(mx.float32)
    else:
        # Same prompt count, hidden size and vocabulary as the recorded A/B run.
        mx.random.seed(77)
        x = mx.random.normal((18, 2304)) * 0.2
        w = mx.random.normal((200058, 16)) @ mx.random.normal((16, 2304)) * 0.005
        col = mx.array([32, 33])
        y = mx.random.normal((18, 2))
    mx.eval(w, x, y)

    class Full(Head):
        def objective(self, mode, p, x, y):
            return loss(self.predict(p, x)[:, col], y, mode)

    full = Full(w, identity="all")
    sparse = Head(w[col], identity="choices")
    report = {
        "hardware": mx.device_info()["device_name"],
        "rows": len(x),
        "vocab": w.shape[0],
        "source": "local" if data else "synthetic",
    }
    for mode in ("rl", "sft"):
        labels = mx.argmax(y, axis=1) if mode == "sft" else y
        slow = Trainer(full, mode)
        fast = Trainer(sparse, mode)
        timing = [[], []]
        delta = 0
        for i in range(35):
            vals = []
            for k, tr in enumerate((slow, fast)):
                t = time.perf_counter()
                vals.append(tr.step(x, labels))
                if i >= 5:
                    timing[k].append((time.perf_counter() - t) * 1000)
            delta = max(delta, abs(vals[0] - vals[1]))
        err = max(
            float(
                mx.max(
                    mx.abs((slow.p[k] if k == "A" else slow.p[k][:, col]) - fast.p[k])
                )
            )
            for k in fast.p
        )
        a, b = map(statistics.median, timing)
        if err >= 1e-4 or delta >= 1e-4:
            raise ValueError((err, delta))
        report[mode] = dict(
            full_ms=a,
            selected_ms=b,
            speedup=a / b,
            max_loss_delta=delta,
            final_adapter_error=err,
        )
        blocks = []
        for j in range(6):
            rust = Trainer(sparse, mode)
            start = time.perf_counter()
            cpu = SmallBatch(rust, x, labels)
            losses = cpu.run(35)
            blocks.append((time.perf_counter() - start) * 1000 / 35)
        diff = max(
            float(
                mx.max(
                    mx.abs((slow.p[k] if k == "A" else slow.p[k][:, col]) - rust.p[k])
                )
            )
            for k in rust.p
        )
        if diff >= 1e-4 or abs(losses[-1] - vals[0]) >= 1e-4:
            raise ValueError((diff, losses[-1], vals[0]))
        # Give both GPU paths the same opportunity to queue work before syncing.
        times = []
        narrow_times = []
        for model, ms in [(full, times), (sparse, narrow_times)]:
            tr = Trainer(model, mode)
            init = (tr.p, tr.m, tr.v)
            mx.eval(*init)
            for j in range(6):
                params, m, v = init
                start = time.perf_counter()
                oks = []
                for step in range(1, 36):
                    value, params, m, v, ok = tr._step(
                        params, m, v, mx.array(step, dtype=mx.float32), x, labels
                    )
                    oks.append(ok)
                    if step % 4 == 0:
                        mx.async_eval(params, m, v, oks)
                mx.eval(params, m, v, oks, value)
                ms.append((time.perf_counter() - start) * 1000 / 35)
                if not all(map(bool, oks)):
                    raise ValueError("Nonfinite benchmark update")

        cpu_ms = statistics.median(blocks[1:])
        total = statistics.median(times[1:])
        report[mode].update(
            cpu_ms=cpu_ms,
            block_full_ms=total,
            block_speedup=total / cpu_ms,
            selected_block_ms=statistics.median(narrow_times[1:]),
            vs_selected=statistics.median(narrow_times[1:]) / cpu_ms,
            raw_ms=dict(full=times[1:], selected=narrow_times[1:], rust=blocks[1:]),
            cpu_error=diff,
        )
        pred = mx.softmax(full.predict(slow.p, x)[:, col], axis=-1)
        got = mx.softmax(sparse.predict(rust.p, x), axis=-1)
        report[mode]["max_probability_error"] = float(mx.max(mx.abs(pred - got)))
        report[mode]["different_greedy_actions"] = int(
            mx.sum(mx.argmax(pred, axis=1) != mx.argmax(got, axis=1))
        )
        if report[mode]["max_probability_error"] > 0.001:
            raise ValueError("Probability mismatch")

    report["guard"] = check()
    print(json.dumps(report, indent=2))
    return report
