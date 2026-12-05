"""The network every rule trains: a stack of blocks plus a linear readout.

Two architectures:
  conv  four conv blocks (64-128-256-256), the CIFAR-10 default
  mlp   three fully connected blocks of 256 units, for MNIST/digits and tests
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_block(c_in, c_out, pool):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
              nn.BatchNorm2d(c_out), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def _mlp_block(d_in, d_out, first):
    layers = [nn.Flatten()] if first else []
    layers += [nn.Linear(d_in, d_out, bias=False), nn.BatchNorm1d(d_out), nn.ReLU()]
    return nn.Sequential(*layers)


class LocalNet(nn.Module):
    def __init__(self, in_shape, n_classes, arch="conv"):
        super().__init__()
        if arch == "conv":
            widths, c = [64, 128, 256, 256], in_shape[0]
            # only pool while the feature map is still larger than 2x2
            size, blocks = in_shape[-1], []
            for i, w in enumerate(widths):
                pool = i > 0 and size > 2
                blocks.append(_conv_block(c, w, pool))
                size, c = (size // 2 if pool else size), w
        elif arch == "mlp":
            d = 1
            for s in in_shape:
                d *= s
            blocks = []
            for i in range(3):
                blocks.append(_mlp_block(d, 256, first=(i == 0)))
                d = 256
        else:
            raise ValueError(f"unknown arch {arch!r} (choose conv, mlp)")
        self.blocks = nn.ModuleList(blocks)

        # record each block's output shape (without the batch dimension)
        self.feat_shapes = []
        was_training = self.training
        self.eval()
        with torch.no_grad():
            h = torch.zeros(2, *in_shape)
            for b in self.blocks:
                h = b(h)
                self.feat_shapes.append(tuple(h.shape[1:]))
        self.train(was_training)

        last = self.feat_shapes[-1]
        if len(last) == 3:
            pool = min(2, last[-1])
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(pool), nn.Flatten(),
                                      nn.Linear(last[0] * pool * pool, n_classes))
        else:
            self.head = nn.Linear(last[0], n_classes)

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(x)
