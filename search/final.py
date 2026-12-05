"""The final comparison: retrain every searcher's best rule on fresh seeds
and report test accuracy.

    python -m search.final --runs runs/agent runs/random runs/tpe

During a search the best validation score is optimistic, because it is the
maximum over many noisy trials. This script is the number to report: seeds
that no search has seen, and the test set, which no search has touched.
Backprop and the starting rule are included for reference.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from harness.data import prepare_dataset
from harness.runner import run_trial_subprocess
from report.tables import append_jsonl, read_jsonl, results_table
from search.space import RULE


def candidates(run_dirs, seed_rule):
    """Yield (method, rule, config) for the references and each search run."""
    yield "backprop (reference)", "bp", None
    yield "start: " + os.path.splitext(os.path.basename(seed_rule))[0], seed_rule, None
    for run in run_dirs:
        records = read_jsonl(os.path.join(run, "trials.jsonl"))
        if not records:
            print(f"skipping {run}: no trials.jsonl")
            continue
        method = records[0].get("searcher", os.path.basename(run))
        best_rule = os.path.join(run, "best_rule.py")
        best_config = os.path.join(run, "best_config.json")
        if os.path.exists(best_rule):
            yield f"best of {method}", best_rule, None
        elif os.path.exists(best_config):
            with open(best_config) as f:
                yield f"best of {method}", RULE, json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="*", default=["runs/agent", "runs/random", "runs/tpe"])
    ap.add_argument("--seed-rule", default="rules/local_ce.py")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--arch", default="conv")
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="runs/final.jsonl")
    args = ap.parse_args(argv)
    prepare_dataset(args.dataset, args.data_dir)

    # crashed runs are tried again on restart; a diverged run is a real result
    done = {(r["method"], r["seed"]) for r in read_jsonl(args.out)
            if r.get("status") in ("ok", "diverged")}
    for method, rule, config in candidates(args.runs, args.seed_rule):
        for seed in args.seeds:
            if (method, seed) in done:
                continue
            result = run_trial_subprocess(
                rule, dataset=args.dataset, arch=args.arch, budget=args.budget, seed=seed,
                device=args.device, config=config, final=True, data_dir=args.data_dir)
            result.update(method=method, seed=seed)
            append_jsonl(args.out, result)
            acc = result.get("test_acc")
            print(f"{method:28s} seed {seed}: "
                  + (f"test acc {100 * acc:.2f}%" if acc is not None else result["status"]),
                  flush=True)
    print("\n" + results_table(read_jsonl(args.out), key=lambda r: r["method"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
