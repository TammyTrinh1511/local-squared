"""Greedy layer-wise cross-entropy.

Every block gets its own small linear classifier and is trained so that its
output is linearly separable. This is the simplest supervised local rule and
the starting point for the search.

Refs: Belilovsky et al. 2019, "Greedy layerwise learning can scale to ImageNet";
      Nokland & Eidnes 2019, "Training neural networks with local error signals".
"""
import torch.nn as nn
import torch.nn.functional as F

HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}
POOL = 2  # the classifier sees a POOL x POOL average-pooled feature map


class AuxClassifier(nn.Module):
    def __init__(self, feat_shape, n_classes):
        super().__init__()
        if len(feat_shape) == 3:
            pool = min(POOL, feat_shape[-1])
            self.net = nn.Sequential(nn.AdaptiveAvgPool2d(pool), nn.Flatten(),
                                     nn.Linear(feat_shape[0] * pool * pool, n_classes))
        else:
            self.net = nn.Linear(feat_shape[0], n_classes)

    def forward(self, h):
        return self.net(h)


def make_aux(l, feat_shape, n_classes):
    return AuxClassifier(feat_shape, n_classes)


def block_loss(l, h, y, aux, ctx):
    return F.cross_entropy(aux(h), y)
