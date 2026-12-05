"""Run a trial in its own process.

Every searcher (agent, random, TPE) and the baseline table go through this
one function, so all of them pay the same start-up cost and none of them can
leave state behind for the next trial.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_trial_subprocess(rule: str, *, dataset: str, arch: str, budget: float,
                         seed: int = 0, device: str = "cpu", config: dict | None = None,
                         final: bool = False, data_dir: str = "data",
                         max_steps: int | None = None, timeout: float | None = None) -> dict:
    rule_arg = rule if rule == "bp" else os.path.abspath(rule)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "result.json")
        cmd = [sys.executable, "-m", "harness.train", "--rule", rule_arg,
               "--dataset", dataset, "--arch", arch, "--budget", str(budget),
               "--seed", str(seed), "--device", device,
               "--data-dir", os.path.abspath(data_dir), "--out", out]
        if config is not None:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path, "w") as f:
                json.dump(config, f)
            cmd += ["--config", cfg_path]
        if final:
            cmd.append("--final")
        if max_steps is not None:
            cmd += ["--max-steps", str(max_steps)]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")  # no __pycache__ beside rules
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT, env=env,
                                  timeout=timeout if timeout else budget + 180)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "rule": rule, "seed": seed,
                    "error": "trial exceeded its time limit",
                    "val_acc": None, "test_acc": None}
        if os.path.exists(out):
            with open(out) as f:
                return json.load(f)
        tail = proc.stderr.strip().splitlines()[-6:]
        return {"status": "error", "rule": rule, "seed": seed,
                "error": tail[-1] if tail else "trainer exited without a result",
                "traceback": tail, "val_acc": None, "test_acc": None}
