"""Every rule trains without error and learns something on a toy problem."""
import glob
import os

import pytest

from agent.validator import static_check
from harness.train import run_trial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = sorted(glob.glob(os.path.join(ROOT, "rules", "*.py")))
NAMES = [os.path.basename(r) for r in RULES]


def test_rules_were_found():
    assert len(RULES) >= 5


@pytest.mark.parametrize("rule", ["bp"] + RULES, ids=["bp"] + NAMES)
def test_rule_learns_digits_with_mlp(rule):
    r = run_trial(rule, dataset="digits", arch="mlp", budget_s=300, max_steps=150)
    assert r["status"] == "ok"
    assert r["steps"] == 150
    assert r["val_acc"] > 0.8  # chance is 0.1
    assert r["test_acc"] is None  # the test set is only scored on request


@pytest.mark.parametrize("rule", ["bp"] + RULES, ids=["bp"] + NAMES)
def test_rule_runs_on_conv_blocks(rule):
    r = run_trial(rule, dataset="digits", arch="conv", budget_s=300, max_steps=5, final=True)
    assert r["status"] == "ok"
    assert 0.0 <= r["test_acc"] <= 1.0


@pytest.mark.parametrize("rule", RULES, ids=NAMES)
def test_handwritten_rules_pass_the_static_check(rule):
    with open(rule) as f:
        assert static_check(f.read()) == []


def test_config_overrides_hyperparameters():
    rule = os.path.join(ROOT, "rules", "composite.py")
    r = run_trial(rule, dataset="digits", arch="mlp", budget_s=300, max_steps=5,
                  config={"lr": 5e-3, "batch_size": 64, "w_sim": 0.5, "w_good": 0.5})
    assert r["status"] == "ok"
    assert r["hparams"]["lr"] == 5e-3 and r["hparams"]["batch_size"] == 64
