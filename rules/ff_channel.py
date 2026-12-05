"""Forward-Forward style goodness, channel-wise competitive variant.

The channels of each block are split into one group per class. A group's
"goodness" is its mean squared activation, and the block is trained so that
the group of the correct class has the highest goodness. Unlike the original
Forward-Forward algorithm this needs no negative samples and no labels
embedded in the input, and it needs no auxiliary parameters at all.

Refs: Hinton 2022, "The Forward-Forward algorithm: some preliminary
      investigations"; Papachristodoulou et al. 2024 (AAAI), "Convolutional
      channel-wise competitive learning for the Forward-Forward algorithm".
"""
import torch.nn.functional as F

HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}


def class_goodness(h, n_classes):
    """Mean squared activation of each class's group of channels: (batch, classes)."""
    usable = h.shape[1] - h.shape[1] % n_classes
    return h[:, :usable].pow(2).reshape(h.shape[0], n_classes, -1).mean(dim=2)


def block_loss(l, h, y, aux, ctx):
    return F.cross_entropy(class_goodness(h, ctx.n_classes), y)
