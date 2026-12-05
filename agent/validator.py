"""Cheap checks that reject a proposal before it costs a training run.

The static check catches mistakes and obvious misuse (file access, imports,
calling backward). It is a guard rail, not a security sandbox: run the agent
on a machine you can throw away, such as a Kaggle or Colab session.
"""
from __future__ import annotations

import ast
import re

ALLOWED_IMPORTS = {"math", "torch", "torch.nn", "torch.nn.functional"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals",
                "vars", "getattr", "setattr", "delattr", "input", "breakpoint"}
BANNED_ATTRS = {"backward", "autograd", "optim", "load", "save", "hub", "jit",
                "multiprocessing", "distributed", "utils"}
MAX_LINES = 200

_CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_HYPOTHESIS = re.compile(r"HYPOTHESIS\s*:\s*(.+)", re.IGNORECASE)


def parse_response(text: str) -> tuple[str, str | None]:
    """Split a model answer into (hypothesis, code). Code is None if absent."""
    m = _HYPOTHESIS.search(text)
    hypothesis = m.group(1).strip().strip("*").strip() if m else ""
    blocks = _CODE.findall(text)
    # the rule is the block that defines block_loss; fall back to the longest
    with_rule = [b for b in blocks if "def block_loss" in b]
    code = (with_rule or sorted(blocks, key=len))[-1] if blocks else None
    return hypothesis[:300], (code.strip() + "\n" if code else None)


def static_check(code: str) -> list[str]:
    """Return a list of problems; empty means the code may be run."""
    if code.count("\n") > MAX_LINES:
        return [f"file is longer than {MAX_LINES} lines"]
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error on line {e.lineno}: {e.msg}"]

    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    problems.append(f"import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                member_ok = (node.module in ALLOWED_IMPORTS and alias.name != "*"
                             and alias.name not in BANNED_ATTRS)
                if submodule not in ALLOWED_IMPORTS and not member_ok:
                    problems.append(f"import of '{submodule}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                problems.append(f"use of '.{node.attr}' is not allowed")
            elif node.attr.startswith("__") and node.attr != "__init__":
                problems.append(f"use of '.{node.attr}' is not allowed")

    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "block_loss" not in funcs:
        problems.append("block_loss(l, h, y, aux, ctx) is not defined")
    elif len(funcs["block_loss"].args.args) != 5:
        problems.append("block_loss must take exactly (l, h, y, aux, ctx)")
    if "make_aux" in funcs and len(funcs["make_aux"].args.args) != 3:
        problems.append("make_aux must take exactly (l, feat_shape, n_classes)")
    return sorted(set(problems))
