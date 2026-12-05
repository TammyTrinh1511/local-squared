"""The acceptance rule, shared by every searcher.

The LLM agent, random search and TPE differ only in how they propose a
candidate. Scoring, the noise margin, the confirmation run and the cost
accounting are the same code for all three, so the comparison between them
is a comparison of proposal quality and nothing else.
"""
from __future__ import annotations

import time

from report.tables import mean_std


def _add(total, value):
    """Sum that stays None until at least one real value arrives."""
    return total if value is None else (total or 0.0) + value


class Costs:
    """What one trial spent: wall-clock and energy, for training and for the LLM."""

    def __init__(self):
        self.train_time_s = 0.0
        self.energy_wh = None
        self.llm_time_s = 0.0
        self.llm_energy_wh = None

    def run(self, fn, *args, **kwargs) -> dict:
        """Call a training function and charge its full wall-clock time,
        including process start-up and runs that crash."""
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        self.train_time_s += time.perf_counter() - t0
        self.energy_wh = _add(self.energy_wh, result.get("energy_wh"))
        return result

    def as_dict(self) -> dict:
        return {"train_time_s": round(self.train_time_s, 2), "energy_wh": self.energy_wh,
                "llm_time_s": round(self.llm_time_s, 2), "llm_energy_wh": self.llm_energy_wh}


def describe_failure(result: dict) -> str:
    tb = result.get("traceback") or []
    return result.get("error") or (tb[-1] if tb else result.get("status", "failed"))


def score_start(train, rule: str, config, seeds, min_delta: float, costs: Costs):
    """Score the starting point on several seeds.

    Returns (best, margin). The spread between seeds is the noise floor:
    a candidate has to beat the incumbent by more than `margin` to be kept.
    """
    runs = [costs.run(train, rule, s, config=config) for s in seeds]
    failed = [r for r in runs if r.get("status") != "ok"]
    if failed:
        raise SystemExit(f"starting rule failed: {describe_failure(failed[0])}")
    best, spread = mean_std([r["val_acc"] for r in runs])
    return best, max(spread, min_delta)


def evaluate(train, rule: str, config, best: float, margin: float,
             seed_a: int, seed_b: int, costs: Costs, smoke_steps: int = 0) -> dict:
    """Train a candidate and decide whether it replaces the incumbent.

    1. optional smoke run of a few steps, to fail fast on broken code
    2. one full run on seed_a
    3. only if that beats best + margin: a second full run on seed_b, and the
       candidate is accepted if the mean of both still beats best + margin
    """
    out = {"status": None, "val_acc": None, "first_val_acc": None, "error": None}
    if smoke_steps:
        smoke = costs.run(train, rule, seed_a, config=config,
                          max_steps=smoke_steps, timeout=180)
        if smoke.get("status") != "ok":
            out.update(status="smoke_failed", error=describe_failure(smoke))
            return out
    first = costs.run(train, rule, seed_a, config=config)
    if first.get("status") != "ok":
        out.update(status=first.get("status", "error"), error=describe_failure(first))
        return out
    out.update(status="rejected", val_acc=first["val_acc"], first_val_acc=first["val_acc"],
               peak_mem_mb=first.get("peak_mem_mb"), steps=first.get("steps"))
    if first["val_acc"] > best + margin:
        second = costs.run(train, rule, seed_b, config=config)
        if second.get("status") == "ok":
            score = (first["val_acc"] + second["val_acc"]) / 2
            out.update(val_acc=score, confirmed=True)
            if score > best + margin:
                out["status"] = "accepted"
    return out
