"""The search space of the non-LLM baselines: settings of rules/composite.py."""
from __future__ import annotations

import math
import random

RULE = "rules/composite.py"

# name: (kind, low, high) or (kind, choices)
SPACE = {
    "lr": ("log", 3e-4, 1e-2),
    "weight_decay": ("log", 1e-5, 1e-2),
    "batch_size": ("choice", [64, 128, 256]),
    "w_pred": ("uniform", 0.0, 1.0),
    "w_sim": ("uniform", 0.0, 1.0),
    "w_good": ("uniform", 0.0, 1.0),
    "pool": ("choice", [1, 2, 4]),
    "aux_hidden": ("choice", [0, 256]),
}

# The starting point: identical to rules/local_ce.py, the agent's seed rule.
START = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128,
         "w_pred": 1.0, "w_sim": 0.0, "w_good": 0.0, "pool": 2, "aux_hidden": 0}


def sample_random(rng: random.Random) -> dict:
    config = {}
    for name, spec in SPACE.items():
        if spec[0] == "log":
            config[name] = math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2])))
        elif spec[0] == "uniform":
            config[name] = rng.uniform(spec[1], spec[2])
        else:
            config[name] = rng.choice(spec[1])
    return config


def suggest_optuna(trial) -> dict:
    config = {}
    for name, spec in SPACE.items():
        if spec[0] == "log":
            config[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif spec[0] == "uniform":
            config[name] = trial.suggest_float(name, spec[1], spec[2])
        else:
            config[name] = trial.suggest_categorical(name, spec[1])
    return config
