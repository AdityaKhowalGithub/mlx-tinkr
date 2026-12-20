"""Run the full local checks from a checkout with the test extras installed."""

from pathlib import Path
import os
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    scripts = {"updates": ["unsat"] * 12, "paired": ["sat", "unsat", "unsat"]}
    for name, expected in scripts.items():
        proc = subprocess.run(
            ["z3", "-T:15", ROOT / "proofs" / (name + ".smt2")],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        if proc.stdout.split() != expected:
            raise SystemExit(f"Unexpected solver response for {name}")
        print(name, expected.count("unsat"), "identities checked", flush=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner().run(suite)
    if result.testsRun == 0 or result.skipped or not result.wasSuccessful():
        sys.exit("Incomplete or failing suite. Check the README for test dependencies.")
    subprocess.run([sys.executable, ROOT / "examples" / "verify.py"], check=True)
