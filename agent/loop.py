"""The search loop: propose, validate, train, measure, keep or revert.

    python -m agent.loop --run runs/agent --llm-model <model> --trials 100

Every trial is appended to <run>/trials.jsonl before the next one starts, so
the loop can be stopped and restarted at any point (free GPU sessions time
out). `--llm-model mock` runs the loop with a scripted stand-in for the LLM.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time

import torch

from agent.llm import ChatClient
from agent.mock import MockClient
from agent.prompt import build_messages
from agent.validator import parse_response, static_check
from harness.data import prepare_dataset
from harness.meters import GpuEnergyMeter
from harness.runner import REPO_ROOT, run_trial_subprocess
from report.tables import append_jsonl, read_jsonl
from search.ratchet import Costs, evaluate, score_start

SMOKE_STEPS = 3


def git_commit(path: str, message: str) -> None:
    """Commit one file, if the run directory is inside a git repository."""
    try:
        subprocess.run(["git", "add", path], cwd=REPO_ROOT, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", message, "--", path], cwd=REPO_ROOT,
                       check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pass


def run_agent(args, client, run_fn=run_trial_subprocess) -> list[dict]:
    rules_dir = os.path.join(args.run, "rules")
    os.makedirs(rules_dir, exist_ok=True)
    log = os.path.join(args.run, "trials.jsonl")
    best_path = os.path.join(args.run, "best_rule.py")
    with open(args.program) as f:
        program = f.read()

    def train(rule, seed, config=None, **kw):
        return run_fn(rule, dataset=args.dataset, arch=args.arch, budget=args.budget,
                      seed=seed, device=args.device, data_dir=args.data_dir,
                      config=config, **kw)

    records = read_jsonl(log)
    if not records:
        costs = Costs()
        best, margin = score_start(train, args.seed_rule, None, args.init_seeds,
                                   args.min_delta, costs)
        shutil.copyfile(args.seed_rule, best_path)
        shutil.copyfile(args.seed_rule, os.path.join(rules_dir, "trial_0000.py"))
        records.append({"trial": 0, "searcher": "agent", "status": "seed",
                        "hypothesis": f"starting rule: {os.path.basename(args.seed_rule)}",
                        "rule_file": "rules/trial_0000.py", "val_acc": best,
                        "best_before": None, "best_after": best, "margin": margin,
                        "model": client.model, **costs.as_dict()})
        append_jsonl(log, records[-1])
        print(f"#0 start: val {best:.2%}, noise margin {margin:.2%}", flush=True)

    best, margin = records[-1]["best_after"], records[0]["margin"]
    with open(best_path) as f:
        best_source = f.read()
    seed_a, seed_b = args.init_seeds[0], args.init_seeds[1]
    deadline = time.time() + args.hours * 3600 if args.hours else None
    llm_failures = 0

    while records[-1]["trial"] < args.trials:
        if deadline and time.time() > deadline:
            print("time limit reached; restart the same command to continue", flush=True)
            break
        trial = records[-1]["trial"] + 1
        costs = Costs()
        rec = {"trial": trial, "searcher": "agent", "status": None, "hypothesis": "",
               "val_acc": None, "error": None, "best_before": best, "model": client.model}

        # 1. propose
        messages = build_messages(program, best_source, best, margin, records, args.history)
        t0 = time.perf_counter()
        try:
            with GpuEnergyMeter(args.llm_gpu) as meter:
                answer = client.complete(messages)
        except Exception as e:  # server down, timeout, malformed reply
            llm_failures += 1
            print(f"LLM call failed ({type(e).__name__}: {e})", flush=True)
            if llm_failures >= 5:
                raise SystemExit("the LLM endpoint failed 5 times in a row; stopping")
            time.sleep(5)
            continue
        llm_failures = 0
        costs.llm_time_s = time.perf_counter() - t0
        costs.llm_energy_wh = meter.energy_wh
        rec["prompt_tokens"] = answer.get("prompt_tokens")
        rec["completion_tokens"] = answer.get("completion_tokens")
        rec["hypothesis"], code = parse_response(answer["text"])

        # 2. validate
        rule_path = os.path.join(rules_dir, f"trial_{trial:04d}.py")
        if code is None:
            rec.update(status="no_code", error="the answer contained no python code block")
        else:
            with open(rule_path, "w") as f:
                f.write(code)
            rec["rule_file"] = os.path.relpath(rule_path, args.run)
            problems = static_check(code)
            if problems:
                rec.update(status="invalid", error="; ".join(problems))

        # 3. train and measure, 4. keep or revert
        if rec["status"] is None:
            rec.update(evaluate(train, rule_path, None, best, margin, seed_a, seed_b,
                                costs, smoke_steps=SMOKE_STEPS))
            if rec["status"] == "accepted":
                best, best_source = rec["val_acc"], code
                shutil.copyfile(rule_path, best_path)
                if args.git_commit:
                    git_commit(best_path, f"trial {trial}: {best:.2%} - {rec['hypothesis'][:60]}")

        rec.update(best_after=best, **costs.as_dict())
        records.append(rec)
        append_jsonl(log, rec)
        shown = f"val {rec['val_acc']:.2%}" if rec["val_acc"] is not None else rec["error"]
        print(f"#{trial} {rec['status']}: {shown} | best {best:.2%} | {rec['hypothesis'][:80]}",
              flush=True)
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="runs/agent", help="directory for this search")
    ap.add_argument("--seed-rule", default="rules/local_ce.py", help="rule the search starts from")
    ap.add_argument("--program", default="program.md", help="the agent's brief")
    ap.add_argument("--trials", type=int, default=100, help="stop after this many trials in total")
    ap.add_argument("--hours", type=float, help="also stop after this much wall-clock time")
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--arch", default="conv")
    ap.add_argument("--budget", type=float, default=120.0, help="training seconds per run")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--init-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min-delta", type=float, default=0.002,
                    help="smallest improvement that counts, in accuracy (0.002 = 0.2 points)")
    ap.add_argument("--history", type=int, default=8, help="past trials shown to the LLM")
    ap.add_argument("--llm-url", default="http://localhost:11434/v1")
    ap.add_argument("--llm-model", required=True, help="model name, or 'mock'")
    ap.add_argument("--llm-gpu", type=int, help="GPU index of the LLM server, to meter its energy")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--allow-remote", action="store_true")
    ap.add_argument("--git-commit", action="store_true", help="commit every accepted rule")
    args = ap.parse_args(argv)
    if len(args.init_seeds) < 2:
        ap.error("--init-seeds needs at least two seeds")

    if args.llm_model == "mock":
        client = MockClient()
    else:
        client = ChatClient(args.llm_url, args.llm_model, args.temperature,
                            allow_remote=args.allow_remote)
    prepare_dataset(args.dataset, args.data_dir)
    run_agent(args, client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
