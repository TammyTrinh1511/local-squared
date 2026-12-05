"""Direct feedback alignment (DFA).

The output error is sent straight to every block through a fixed random
matrix, instead of being backpropagated through the layers above. Written as
a loss: L = sum(h * B e), whose gradient with respect to h is exactly the
DFA teaching signal B e.

The harness computes the output error with an extra forward pass without
gradients (NEEDS_GLOBAL_ERROR), so DFA pays for two forward passes per step.

Ref: Nokland 2016, "Direct feedback alignment provides learning in deep
neural networks".
"""
import math

import torch
import torch.nn as nn

HPARAMS = {"lr": 1e-3, "weight_decay": 5e-4, "batch_size": 128}
NEEDS_GLOBAL_ERROR = True


class Feedback(nn.Module):
    """Fixed random projection from the output error to a block's output."""

    def __init__(self, feat_shape, n_classes):
        super().__init__()
        dim = math.prod(feat_shape)
        self.register_buffer("B", torch.randn(n_classes, dim) / math.sqrt(dim))

    def forward(self, error):
        return error @ self.B


def make_aux(l, feat_shape, n_classes):
    return Feedback(feat_shape, n_classes)


def block_loss(l, h, y, aux, ctx):
    signal = aux(ctx.global_error).view_as(h)
    return (h * signal).sum() / h.shape[0]
