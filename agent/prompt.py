"""Build the messages sent to the LLM for one proposal."""
from __future__ import annotations

SYSTEM = """You are a machine learning researcher improving a LOCAL learning rule.
A local rule trains every block of a neural network from its own loss. No \
gradient flows between blocks: the training harness cuts it. You edit one \
Python file, rule.py, and you are scored by validation accuracy after a fixed \
training time.

{program}

Answer in exactly this format and nothing else:

HYPOTHESIS: one sentence saying what you change and why it should help
```python
# the complete new rule.py
```"""

USER = """Current best rule (validation accuracy {best:.2%}). A new rule is kept \
only if it beats this by more than {margin:.2%}.

```python
{source}```

{history}

Propose one new rule.py. Change one idea at a time, and do not repeat an idea \
that was already rejected."""


def format_trial(r: dict) -> str:
    status = r.get("status", "?")
    line = f"#{r.get('trial')} {status}"
    if r.get("val_acc") is not None:
        line += f", val {r['val_acc']:.2%}"
    if r.get("hypothesis"):
        line += f" | idea: {r['hypothesis']}"
    if r.get("error") and status not in ("accepted", "rejected"):
        line += f" | problem: {str(r['error'])[:200]}"
    return line


def build_messages(program: str, source: str, best: float, margin: float,
                   records: list[dict], n_history: int = 8) -> list[dict]:
    trials = [r for r in records if r.get("status") != "seed"][-n_history:]
    if trials:
        history = "Recent trials, oldest first:\n" + "\n".join(format_trial(r) for r in trials)
    else:
        history = "No trials yet."
    if not source.endswith("\n"):
        source += "\n"
    return [
        {"role": "system", "content": SYSTEM.format(program=program.strip())},
        {"role": "user", "content": USER.format(best=best, margin=margin,
                                                source=source, history=history)},
    ]
