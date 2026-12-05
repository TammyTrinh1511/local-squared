"""Build the results page: tables, the search curve and the baseline figure.

    python -m report.make_report --runs runs/agent runs/random runs/tpe

Reads runs/baselines.jsonl, runs/final.jsonl and each run's trials.jsonl,
whichever exist, and writes results.md plus PNG figures to --out.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from report.tables import mean_std, read_jsonl, results_table, rule_name  # noqa: E402

# Color follows the searcher, never its position in the plot.
SERIES = {"agent": "#257de0", "random": "#f47230", "tpe": "#00b894"}
EXTRA = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def load_runs(run_dirs):
    runs = {}
    for d in run_dirs:
        records = read_jsonl(os.path.join(d, "trials.jsonl"))
        if records:
            runs[records[0].get("searcher") or os.path.basename(d)] = records
    return runs


def cumulative_cost(records, unit):
    """Running total of what the search has spent after each trial."""
    total, out = 0.0, []
    for r in records:
        if unit == "wh":
            total += (r.get("energy_wh") or 0.0) + (r.get("llm_energy_wh") or 0.0)
        else:
            total += ((r.get("train_time_s") or 0.0) + (r.get("llm_time_s") or 0.0)) / 60
        out.append(total)
    return out


def has_energy(runs):
    return all(any(r.get("energy_wh") for r in records) for records in runs.values())


def spread_labels(values, min_gap):
    """Move label positions apart until none are closer than min_gap."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    placed = list(values)
    for a, b in zip(order, order[1:]):
        if placed[b] - placed[a] < min_gap:
            placed[b] = placed[a] + min_gap
    return placed


def plot_search_curve(runs, path):
    unit = "wh" if has_energy(runs) else "min"
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    extra = iter(EXTRA)
    ends = []
    for name, records in runs.items():
        color = SERIES.get(name) or next(extra)
        xs = cumulative_cost(records, unit)
        ys = [100 * r["best_after"] for r in records]
        ax.step(xs, ys, where="post", color=color, linewidth=2, label=name,
                solid_capstyle="round", solid_joinstyle="round")
        ax.plot(xs[-1], ys[-1], "o", color=color, markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ends.append((xs[-1], ys[-1], name))
    lo, hi = ax.get_ylim()
    label_y = spread_labels([y for _, y, _ in ends], 0.06 * (hi - lo))
    for (x, y, name), ly in zip(ends, label_y):
        ax.annotate(f"{name}  {y:.1f}%", (x, ly), xytext=(8, 0),
                    textcoords="offset points", va="center", color=TEXT)
    ax.set_xlim(0, 1.3 * max(x for x, _, _ in ends))  # room for the end labels
    ax.set_xlabel("cumulative GPU energy (Wh), LLM included" if unit == "wh"
                  else "cumulative wall-clock time (minutes), LLM included")
    ax.set_ylabel("best validation accuracy (%)")
    ax.set_title("Search progress at equal cost", loc="left", color=TEXT, fontsize=12, pad=12)
    if len(runs) > 1:
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=len(runs),
                  borderaxespad=0.2, handlelength=1.4, columnspacing=1.4)
    fig.savefig(path)
    plt.close(fig)


def plot_baselines(records, path):
    groups = {}
    for r in records:
        if r.get("status") == "ok":
            groups.setdefault(rule_name(r["rule"]), []).append(r)
    if not groups:
        return False

    def stat(name, key):
        return mean_std([r.get(key) for r in groups[name]])

    acc_key = "test_acc" if all(stat(n, "test_acc")[0] is not None for n in groups) else "val_acc"
    names = sorted(groups, key=lambda n: stat(n, acc_key)[0])
    use_energy = all(stat(n, "energy_wh")[0] is not None for n in names)
    panels = [("peak_mem_mb", "peak memory (MB)", "{:.0f}"),
              ("energy_wh", "GPU energy per run (Wh)", "{:.2f}") if use_energy
              else ("steps", "training steps within the budget", "{:.0f}")]

    fig, axes = plt.subplots(1, 3, figsize=(10, 0.5 * len(names) + 1.6), dpi=160, sharey=True)
    color, rows = SERIES["agent"], range(len(names))
    labels = ["backprop (reference)" if n == "bp" else n for n in names]

    ax = axes[0]
    means = [100 * stat(n, acc_key)[0] for n in names]
    stds = [100 * stat(n, acc_key)[1] for n in names]
    ax.errorbar(means, rows, xerr=stds, fmt="o", color=color, ecolor=color, elinewidth=2,
                markersize=8, markeredgecolor="white", markeredgewidth=2)
    for m, s, row in zip(means, stds, rows):
        ax.annotate(f"{m:.1f}", (m + s, row), xytext=(8, 0), textcoords="offset points",
                    va="center", color=TEXT)
    ax.margins(x=0.25)
    ax.set_yticks(list(rows), labels)
    ax.set_xlabel(f"{acc_key.split('_')[0]} accuracy (%), mean ± std over seeds")
    ax.grid(axis="y", visible=False)

    for ax, (key, label, fmt) in zip(axes[1:], panels):
        values = [stat(n, key)[0] for n in names]
        ax.barh(list(rows), values, height=0.45, color=color)
        for v, row in zip(values, rows):
            ax.annotate(fmt.format(v), (v, row), xytext=(5, 0), textcoords="offset points",
                        va="center", color=TEXT)
        ax.margins(x=0.2)
        ax.set_xlim(left=0)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    fig.suptitle("Local rules against backprop, same time budget", x=0.01, ha="left",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def search_summary(runs) -> str:
    lines = ["| searcher | trials | accepted | failed before scoring | best val acc (%) "
             "| total time (min) | LLM share of time | total energy (Wh) |",
             "|---|---|---|---|---|---|---|---|"]
    for name, records in runs.items():
        trials = [r for r in records if r["status"] != "seed"]
        status = Counter(r["status"] for r in trials)
        failed = sum(v for k, v in status.items() if k not in ("accepted", "rejected"))
        train = sum(r.get("train_time_s") or 0 for r in records)
        llm = sum(r.get("llm_time_s") or 0 for r in records)
        energy = cumulative_cost(records, "wh")[-1]
        lines.append("| {} | {} | {} | {} | {:.2f} | {:.1f} | {:.0%} | {} |".format(
            name, len(trials), status["accepted"], failed, 100 * records[-1]["best_after"],
            (train + llm) / 60, llm / (train + llm) if train + llm else 0,
            f"{energy:.2f}" if energy else "n/a"))
    return "\n".join(lines)


def lineage(records) -> str:
    lines = ["| trial | val acc (%) | change | rule file |", "|---|---|---|---|"]
    for r in records:
        if r["status"] in ("seed", "accepted"):
            lines.append("| {} | {:.2f} | {} | `{}` |".format(
                r["trial"], 100 * r["val_acc"], r.get("hypothesis", "").replace("|", "/"),
                r.get("rule_file", "")))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baselines", default="runs/baselines.jsonl")
    ap.add_argument("--final", default="runs/final.jsonl")
    ap.add_argument("--runs", nargs="*", default=["runs/agent", "runs/random", "runs/tpe"])
    ap.add_argument("--out", default="report/out")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    md = ["# Results", ""]
    baselines = read_jsonl(args.baselines)
    if baselines:
        md += ["## Hand-written rules", "", results_table(baselines), ""]
        if plot_baselines(baselines, os.path.join(args.out, "baselines.png")):
            md += ["![baselines](baselines.png)", ""]
    runs = load_runs(args.runs)
    if runs:
        plot_search_curve(runs, os.path.join(args.out, "search_curve.png"))
        md += ["## Search", "", search_summary(runs), "", "![search curve](search_curve.png)", ""]
        if "agent" in runs:
            md += ["### Rules the agent kept", "", lineage(runs["agent"]), ""]
    final = read_jsonl(args.final)
    if final:
        md += ["## Final comparison (fresh seeds, test set)", "",
               results_table(final, key=lambda r: r["method"]), ""]
    if len(md) == 2:
        print("nothing to report yet: no logs found")
        return 1
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("\n".join(md))
    print(f"wrote {os.path.join(args.out, 'results.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
