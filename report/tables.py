"""Read JSONL logs and turn them into markdown tables."""
from __future__ import annotations

import json
import os
import statistics


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def mean_std(values) -> tuple[float | None, float | None]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt_pct(values) -> str:
    m, s = mean_std(values)
    return "n/a" if m is None else f"{100 * m:.2f} ± {100 * s:.2f}"


def fmt_num(values, digits=1) -> str:
    m, _ = mean_std(values)
    return "n/a" if m is None else f"{m:.{digits}f}"


def rule_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def results_table(records: list[dict], key=lambda r: rule_name(r["rule"])) -> str:
    """One row per group: accuracy as mean ± std over seeds, mean cost."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(key(r), []).append(r)
    lines = ["| rule | seeds | val acc (%) | test acc (%) | train time (s) | energy (Wh) | peak mem (MB) | failed |",
             "|---|---|---|---|---|---|---|---|"]
    for name, rs in groups.items():
        ok = [r for r in rs if r.get("status") == "ok"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            name, len(ok),
            fmt_pct([r.get("val_acc") for r in ok]),
            fmt_pct([r.get("test_acc") for r in ok]),
            fmt_num([r.get("train_time_s") for r in ok]),
            fmt_num([r.get("energy_wh") for r in ok], 3),
            fmt_num([r.get("peak_mem_mb") for r in ok], 0),
            len(rs) - len(ok)))
    return "\n".join(lines)
