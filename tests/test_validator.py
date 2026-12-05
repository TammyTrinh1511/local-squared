"""The static check and the answer parser."""
import pytest

from agent.llm import ChatClient
from agent.validator import parse_response, static_check

GOOD = """import torch.nn.functional as F

def block_loss(l, h, y, aux, ctx):
    return h.pow(2).mean()
"""


def test_good_rule_passes():
    assert static_check(GOOD) == []


@pytest.mark.parametrize("code, expected", [
    ("import os\n" + GOOD, "import of 'os'"),
    ("import torch.optim\n" + GOOD, "import of 'torch.optim'"),
    ("from torch import autograd\n" + GOOD, "torch.autograd"),
    ("from torch import *\n" + GOOD, "torch.*"),
    (GOOD.replace("return", "open('x'); return"), "'open'"),
    (GOOD.replace("return", "h.sum().backward(); return"), ".backward"),
    (GOOD.replace("return", "h.__class__; return"), ".__class__"),
    (GOOD.replace("block_loss", "loss"), "is not defined"),
    (GOOD.replace("aux, ctx", "ctx"), "exactly"),
    ("def block_loss(l, h, y, aux, ctx):\n    return (", "syntax error"),
    (GOOD + "\n" * 300, "longer than"),
])
def test_bad_rules_are_rejected(code, expected):
    problems = static_check(code)
    assert problems and any(expected in p for p in problems), problems


def test_parse_response_extracts_hypothesis_and_code():
    text = f"HYPOTHESIS: smoother targets help.\n```python\n{GOOD}```\nDone."
    hypothesis, code = parse_response(text)
    assert hypothesis == "smoother targets help."
    assert code == GOOD


def test_parse_response_prefers_the_block_with_the_rule():
    text = f"```python\nprint('example')\n```\n```python\n{GOOD}```"
    assert parse_response(text)[1] == GOOD


def test_parse_response_without_code():
    assert parse_response("I would try label smoothing.") == ("", None)


def test_client_refuses_remote_endpoints():
    with pytest.raises(ValueError):
        ChatClient("https://api.example.com/v1", "some-model")
    ChatClient("http://localhost:11434/v1", "some-model")
