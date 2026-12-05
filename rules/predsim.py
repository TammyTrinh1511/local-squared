"""Prediction + similarity matching ("predsim").

Two local losses per block: a local classifier (pred), and a similarity
matching term (sim) that makes examples of the same class have similar
activations. Simplified from the paper: the sim term is computed directly on
the block output instead of on an extra convolution.

Ref: Nokland & Eidnes 2019, "Training neural networks with local error signals".
"""
import torch.nn as nn
import torch.nn.functional as F

HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}
BETA = 0.99  # weight of the sim term, as in the paper
POOL = 2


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


def similarity(z):
    """Cosine similarity between all pairs of examples in the batch."""
    if z.dim() == 4:
        z = z.flatten(2).std(dim=2)  # one number per feature map
    z = z - z.mean(dim=1, keepdim=True)
    z = F.normalize(z, dim=1)
    return (z @ z.t()).clamp(-1, 1)


def make_aux(l, feat_shape, n_classes):
    return AuxClassifier(feat_shape, n_classes)


def block_loss(l, h, y, aux, ctx):
    pred = F.cross_entropy(aux(h), y)
    sim = F.mse_loss(similarity(h), similarity(ctx.y_onehot))
    return (1 - BETA) * pred + BETA * sim
