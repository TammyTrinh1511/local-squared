"""Train backprop and every hand-written local rule under the same budget.

    python -m harness.baselines --dataset cifar10 --budget 120 --seeds 0 1 2

Results are appended to a JSONL file, so an interrupted run can be restarted
and only the missing (rule, seed) pairs are trained.
"""
from __future__ import annotations

import argparse

import torch

from harness.data import prepare_dataset
from harness.runner import run_trial_subprocess
from report.tables import append_jsonl, read_jsonl, results_table

RULES = ["bp", "rules/local_ce.py", "rules/predsim.py", "rules/ff_channel.py", "rules/dfa.py"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--arch", default="conv")
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="runs/baselines.jsonl")
    args = ap.parse_args(argv)
    prepare_dataset(args.dataset, args.data_dir)

    def same_setup(r):
        return (r.get("dataset"), r.get("arch"), r.get("budget_s")) == \
               (args.dataset, args.arch, args.budget)

    # runs that crashed (wrong device, out of memory, timeout) are tried again on restart;
    # a diverged run is a real result for that rule and is kept
    done = {(r["rule"], r["seed"]) for r in read_jsonl(args.out)
            if same_setup(r) and r.get("status") in ("ok", "diverged")}
    for rule in args.rules:
        for seed in args.seeds:
            if (rule, seed) in done:
                continue
            result = run_trial_subprocess(
                rule, dataset=args.dataset, arch=args.arch, budget=args.budget,
                seed=seed, device=args.device, final=True, data_dir=args.data_dir)
            # keep the path as given, so the same (rule, seed) is skipped on restart
            result.update(rule=rule, seed=seed, dataset=args.dataset,
                          arch=args.arch, budget_s=args.budget)
            append_jsonl(args.out, result)
            acc = result.get("val_acc")
            print(f"{rule:24s} seed {seed}: {result['status']}"
                  + (f", val acc {100 * acc:.2f}%" if acc is not None else
                     f" ({result.get('error', '')})"), flush=True)

    records = [r for r in read_jsonl(args.out) if same_setup(r)]
    print("\n" + results_table(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
