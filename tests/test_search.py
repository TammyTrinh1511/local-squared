"""The acceptance rule and both search loops, with training replaced by a fake."""
import os
from types import SimpleNamespace

from agent.loop import run_agent
from agent.mock import MockClient
from report.tables import read_jsonl
from search.ratchet import Costs, evaluate
from search.run import run_search

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def scripted(*results):
    """A train function that returns the given results in order."""
    calls, queue = [], list(results)

    def train(rule, seed, config=None, **kw):
        calls.append({"seed": seed, **kw})
        r = queue.pop(0)
        return r if isinstance(r, dict) else {"status": "ok", "val_acc": r}
    return train, calls


def run_evaluate(train, **kw):
    return evaluate(train, "rule.py", None, best=0.70, margin=0.01,
                    seed_a=0, seed_b=1, costs=Costs(), **kw)


def test_not_better_is_rejected_after_one_run():
    train, calls = scripted(0.705)
    out = run_evaluate(train)
    assert out["status"] == "rejected" and len(calls) == 1


def test_lucky_first_seed_is_caught_by_the_confirmation_run():
    train, calls = scripted(0.80, 0.60)
    out = run_evaluate(train)
    assert out["status"] == "rejected" and len(calls) == 2
    assert abs(out["val_acc"] - 0.70) < 1e-9
    assert [c["seed"] for c in calls] == [0, 1]


def test_confirmed_improvement_is_accepted():
    train, _ = scripted(0.80, 0.76)
    out = run_evaluate(train)
    assert out["status"] == "accepted" and abs(out["val_acc"] - 0.78) < 1e-9


def test_failed_smoke_run_skips_training():
    train, calls = scripted({"status": "error", "error": "NameError: x"})
    out = run_evaluate(train, smoke_steps=3)
    assert out["status"] == "smoke_failed" and "NameError" in out["error"]
    assert len(calls) == 1 and calls[0]["max_steps"] == 3


def test_diverged_run_is_reported():
    train, _ = scripted({"status": "diverged"})
    assert run_evaluate(train)["status"] == "diverged"


def fake_run_fn(rule, *, seed=0, config=None, **kw):
    """Deterministic stand-in for a training run."""
    if config is not None:
        return {"status": "ok", "val_acc": 0.5 + 0.1 * config["w_sim"]}
    with open(rule) as f:
        source = f.read()
    if "undefined_weight" in source:
        return {"status": "error", "error": "NameError: name 'undefined_weight' is not defined"}
    return {"status": "ok", "val_acc": 0.9 if "label_smoothing" in source else 0.5}


def agent_args(run, trials):
    return SimpleNamespace(
        run=str(run), seed_rule=os.path.join(ROOT, "rules", "local_ce.py"),
        program=os.path.join(ROOT, "program.md"), trials=trials, hours=None,
        dataset="digits", arch="mlp", budget=1.0, device="cpu", data_dir="data",
        init_seeds=[0, 1, 2], min_delta=0.002, history=8, llm_gpu=None, git_commit=False)


def test_agent_loop_covers_every_outcome_and_resumes(tmp_path):
    records = run_agent(agent_args(tmp_path, 5), MockClient(), run_fn=fake_run_fn)
    assert [r["status"] for r in records] == \
        ["seed", "no_code", "invalid", "smoke_failed", "accepted", "rejected"]
    assert records[4]["best_before"] == 0.5 and records[4]["best_after"] == 0.9
    with open(tmp_path / "best_rule.py") as f:
        assert "label_smoothing" in f.read()

    # a restart continues from the log instead of starting over
    client = MockClient()
    records = run_agent(agent_args(tmp_path, 7), client, run_fn=fake_run_fn)
    assert [r["trial"] for r in records] == list(range(8))
    assert client.calls == 2 and records[-1]["best_after"] == 0.9
    assert read_jsonl(str(tmp_path / "trials.jsonl")) == records


def test_agent_sees_its_own_failures(tmp_path):
    prompts = []

    class Recorder(MockClient):
        def complete(self, messages):
            prompts.append(messages[-1]["content"])
            return super().complete(messages)

    run_agent(agent_args(tmp_path, 4), Recorder(), run_fn=fake_run_fn)
    assert "No trials yet." in prompts[0]
    assert "import of 'os' is not allowed" in prompts[2]
    assert "undefined_weight" in prompts[3]


def search_args(run, method, trials):
    return SimpleNamespace(
        run=str(run), method=method, trials=trials, hours=None, dataset="digits",
        arch="mlp", budget=1.0, device="cpu", data_dir="data", init_seeds=[0, 1, 2],
        min_delta=0.002, search_seed=0)


def test_random_search_is_reproducible_and_resumes(tmp_path):
    a = run_search(search_args(tmp_path / "a", "random", 6), run_fn=fake_run_fn)
    run_search(search_args(tmp_path / "b", "random", 3), run_fn=fake_run_fn)
    b = run_search(search_args(tmp_path / "b", "random", 6), run_fn=fake_run_fn)
    assert [r["config"] for r in a] == [r["config"] for r in b]
    best = [r["best_after"] for r in a]
    assert best == sorted(best) and best[-1] > best[0]
    assert os.path.exists(tmp_path / "a" / "best_config.json")


def test_tpe_search_runs(tmp_path):
    records = run_search(search_args(tmp_path, "tpe", 4), run_fn=fake_run_fn)
    assert len(records) == 5 and all(r["status"] in ("seed", "accepted", "rejected")
                                     for r in records)
