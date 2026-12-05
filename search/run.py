"""Non-LLM search baselines: random search and TPE over rules/composite.py.

    python -m search.run --method random --run runs/random --trials 100
    python -m search.run --method tpe    --run runs/tpe    --trials 100

Both start from the same rule as the agent and use the same acceptance rule
(search/ratchet.py). Like the agent loop, a run can be stopped and restarted.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch

from harness.data import prepare_dataset
from harness.runner import run_trial_subprocess
from report.tables import append_jsonl, read_jsonl
from search.ratchet import Costs, evaluate, score_start
from search.space import RULE, START, sample_random, suggest_optuna


def run_search(args, run_fn=run_trial_subprocess) -> list[dict]:
    os.makedirs(args.run, exist_ok=True)
    log = os.path.join(args.run, "trials.jsonl")
    best_path = os.path.join(args.run, "best_config.json")

    def train(rule, seed, config=None, **kw):
        return run_fn(rule, dataset=args.dataset, arch=args.arch, budget=args.budget,
                      seed=seed, device=args.device, data_dir=args.data_dir,
                      config=config, **kw)

    def save_best(config):
        with open(best_path, "w") as f:
            json.dump(config, f, indent=2)

    study = None
    if args.method == "tpe":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize", study_name="tpe", load_if_exists=True,
            storage=f"sqlite:///{os.path.abspath(os.path.join(args.run, 'optuna.db'))}",
            sampler=optuna.samplers.TPESampler(seed=args.search_seed))

    records = read_jsonl(log)
    if not records:
        costs = Costs()
        best, margin = score_start(train, RULE, START, args.init_seeds, args.min_delta, costs)
        save_best(START)
        records.append({"trial": 0, "searcher": args.method, "status": "seed",
                        "config": START, "val_acc": best, "best_before": None,
                        "best_after": best, "margin": margin, **costs.as_dict()})
        append_jsonl(log, records[-1])
        print(f"#0 start: val {best:.2%}, noise margin {margin:.2%}", flush=True)

    best, margin = records[-1]["best_after"], records[0]["margin"]
    seed_a, seed_b = args.init_seeds[0], args.init_seeds[1]
    deadline = time.time() + args.hours * 3600 if args.hours else None

    while records[-1]["trial"] < args.trials:
        if deadline and time.time() > deadline:
            print("time limit reached; restart the same command to continue", flush=True)
            break
        trial = records[-1]["trial"] + 1
        if study is not None:
            handle = study.ask()
            config = suggest_optuna(handle)
        else:
            # seeded by trial number, so a restarted run draws the same sequence
            config = sample_random(random.Random(f"{args.search_seed}-{trial}"))

        costs = Costs()
        out = evaluate(train, RULE, config, best, margin, seed_a, seed_b, costs)
        if study is not None:
            if out["first_val_acc"] is None:
                study.tell(handle, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(handle, out["first_val_acc"])
        if out["status"] == "accepted":
            best = out["val_acc"]
            save_best(config)

        rec = {"trial": trial, "searcher": args.method, "config": config,
               "best_before": records[-1]["best_after"], "best_after": best,
               **out, **costs.as_dict()}
        records.append(rec)
        append_jsonl(log, rec)
        shown = f"val {rec['val_acc']:.2%}" if rec["val_acc"] is not None else rec["error"]
        print(f"#{trial} {rec['status']}: {shown} | best {best:.2%}", flush=True)
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True, choices=["random", "tpe"])
    ap.add_argument("--run", help="directory for this search (default runs/<method>)")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--hours", type=float)
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--arch", default="conv")
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--init-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min-delta", type=float, default=0.002)
    ap.add_argument("--search-seed", type=int, default=0)
    args = ap.parse_args(argv)
    if len(args.init_seeds) < 2:
        ap.error("--init-seeds needs at least two seeds")
    args.run = args.run or os.path.join("runs", args.method)
    prepare_dataset(args.dataset, args.data_dir)
    run_search(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
