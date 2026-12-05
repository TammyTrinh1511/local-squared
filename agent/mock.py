'''A scripted stand-in for the LLM.

`--llm-model mock` runs the whole loop without any model: useful to check an
installation, and used by the tests. The script covers every path through the
loop: no code, forbidden code, code that crashes, and two valid proposals.
'''
from __future__ import annotations

_HEADER = '''import torch.nn as nn
import torch.nn.functional as F

HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}


class Aux(nn.Module):
    def __init__(self, feat_shape, n_classes, hidden=0):
        super().__init__()
        if len(feat_shape) == 3:
            pool = min(2, feat_shape[-1])
            layers = [nn.AdaptiveAvgPool2d(pool), nn.Flatten()]
            dim = feat_shape[0] * pool * pool
        else:
            layers, dim = [], feat_shape[0]
        if hidden:
            layers += [nn.Linear(dim, hidden), nn.ReLU()]
            dim = hidden
        layers.append(nn.Linear(dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, h):
        return self.net(h)

'''

_SMOOTHING = _HEADER + '''
def make_aux(l, feat_shape, n_classes):
    return Aux(feat_shape, n_classes)


def block_loss(l, h, y, aux, ctx):
    return F.cross_entropy(aux(h), y, label_smoothing=0.1)
'''

_HIDDEN = _HEADER + '''
def make_aux(l, feat_shape, n_classes):
    return Aux(feat_shape, n_classes, hidden=128)


def block_loss(l, h, y, aux, ctx):
    return F.cross_entropy(aux(h), y)
'''

_CRASH = _HEADER + '''
def make_aux(l, feat_shape, n_classes):
    return Aux(feat_shape, n_classes)


def block_loss(l, h, y, aux, ctx):
    return F.cross_entropy(aux(h), y) + undefined_weight * h.mean()
'''

_FORBIDDEN = '''import os
import torch.nn.functional as F


def block_loss(l, h, y, aux, ctx):
    os.system("echo hello")
    return h.pow(2).mean()
'''


def _answer(hypothesis: str, code: str) -> str:
    return f"HYPOTHESIS: {hypothesis}\n```python\n{code}```\n"


SCRIPT = [
    "I would try label smoothing, it usually helps generalization.",
    _answer("Shell out to check the environment.", _FORBIDDEN),
    _answer("Add a learned feature penalty to regularize the block.", _CRASH),
    _answer("Label smoothing keeps local classifiers from overfitting.", _SMOOTHING),
    _answer("A hidden layer in the auxiliary classifier gives richer targets.", _HIDDEN),
]


class MockClient:
    model = "mock"

    def __init__(self, script: list[str] | None = None):
        self.script = script or SCRIPT
        self.calls = 0

    def complete(self, messages: list[dict]) -> dict:
        text = self.script[self.calls % len(self.script)]
        self.calls += 1
        return {"text": text, "prompt_tokens": None, "completion_tokens": None}
