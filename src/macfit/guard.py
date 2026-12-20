import os
import re
import resource
import shutil
import subprocess
import time

import mlx.core as mx

start = time.monotonic()


def check():
    pressure = int(
        subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
    )
    speed = min(
        [100]
        + list(
            map(
                int,
                re.findall(
                    r"CPU_Speed_Limit\s*=\s*(\d+)",
                    subprocess.check_output(["pmset", "-g", "therm"], text=True),
                ),
            )
        )
    )
    stats = dict(
        seconds=round(time.monotonic() - start, 2),
        cpu_seconds=round(time.process_time(), 2),
        rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20,
        metal_peak_mib=mx.get_peak_memory() >> 20,
        free_gib=shutil.disk_usage(".").free >> 30,
        pressure=pressure,
        speed=speed,
    )
    if (
        pressure != 1
        or speed < 85
        or stats["free_gib"] < 20
        or mx.get_active_memory() > 7 << 30
        or stats["seconds"] > float(os.getenv("MACFIT_SECONDS", "inf"))
    ):
        raise RuntimeError(f"Resource guard stopped job: {stats}")
    return stats


_last = -1.0


def tick():
    """Bound monitoring overhead for repeated small local SDK calls."""
    global _last
    now = time.monotonic()
    if now - _last >= 2:
        check()
        _last = now
