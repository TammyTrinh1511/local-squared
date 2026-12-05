"""Datasets held entirely in memory on the training device.

A fixed time budget only makes runs comparable if no time is lost in data
loading, so every dataset is loaded once as a tensor and batches are sliced
from it directly. The train/val/test split is fixed (SPLIT_SEED) and never
depends on the trial seed: every rule is scored on the same validation set.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

SPLIT_SEED = 1234


@dataclass
class Data:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    n_classes: int
    flip: bool  # random horizontal flip during training

    @property
    def in_shape(self) -> tuple:
        return tuple(self.x_train.shape[1:])


def _standardize(train, *others):
    dims = (0, 2, 3)
    mean = train.mean(dim=dims, keepdim=True)
    std = train.std(dim=dims, keepdim=True).clamp_min(1e-6)
    return [(t - mean) / std for t in (train, *others)]


def _split_val(x, y, n_val):
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(len(x), generator=g)
    val, train = perm[:n_val], perm[n_val:]
    return x[train], y[train], x[val], y[val]


def _load_digits():
    """8x8 handwritten digits bundled with scikit-learn. No download.

    Used for tests and CPU smoke runs only.
    """
    from sklearn.datasets import load_digits

    d = load_digits()
    x = torch.tensor(d.images, dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(d.target, dtype=torch.long)
    g = torch.Generator().manual_seed(SPLIT_SEED)
    perm = torch.randperm(len(x), generator=g)
    x, y = x[perm], y[perm]
    n_test = len(x) // 5
    x_test, y_test, x, y = x[:n_test], y[:n_test], x[n_test:], y[n_test:]
    return x, y, x_test, y_test, 10, n_test, False


def _load_torchvision(name, data_dir):
    import numpy as np
    from torchvision import datasets

    cls = {"cifar10": datasets.CIFAR10, "mnist": datasets.MNIST}[name]
    tr = cls(data_dir, train=True, download=True)
    te = cls(data_dir, train=False, download=True)

    def to_tensor(ds):
        x = torch.as_tensor(np.asarray(ds.data), dtype=torch.float32) / 255.0
        x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
        y = torch.as_tensor(np.asarray(ds.targets), dtype=torch.long)
        return x.contiguous(), y

    x, y = to_tensor(tr)
    x_test, y_test = to_tensor(te)
    n_val = 5000 if name == "cifar10" else 6000
    return x, y, x_test, y_test, 10, n_val, name == "cifar10"


def prepare_dataset(name: str, data_dir: str = "data") -> None:
    """Download a dataset if it is missing, without loading it.

    Every entry point calls this once before its first trial. Otherwise the
    first trial downloads the data inside its time limit (CIFAR-10 is 170 MB
    from a slow server) and is charged for the download.
    """
    if name not in ("cifar10", "mnist"):
        return
    from torchvision import datasets

    cls = {"cifar10": datasets.CIFAR10, "mnist": datasets.MNIST}[name]
    print(f"checking {name} in {data_dir} (downloads once if missing)...", flush=True)
    cls(data_dir, train=True, download=True)
    cls(data_dir, train=False, download=True)


def load_data(name: str, device, data_dir: str = "data") -> Data:
    if name == "digits":
        x, y, x_test, y_test, n_classes, n_val, flip = _load_digits()
    elif name in ("cifar10", "mnist"):
        x, y, x_test, y_test, n_classes, n_val, flip = _load_torchvision(name, data_dir)
    else:
        raise ValueError(f"unknown dataset {name!r} (choose digits, mnist, cifar10)")
    x_train, y_train, x_val, y_val = _split_val(x, y, n_val)
    x_train, x_val, x_test = _standardize(x_train, x_val, x_test)
    to = lambda t: t.to(device)
    return Data(to(x_train), to(y_train), to(x_val), to(y_val),
                to(x_test), to(y_test), n_classes, flip)


def train_batches(data: Data, batch_size: int, generator: torch.Generator):
    """Endless stream of shuffled training batches. Yields (x, y, epoch)."""
    n = len(data.x_train)
    batch_size = min(batch_size, n)
    epoch = 0
    while True:
        perm = torch.randperm(n, generator=generator).to(data.x_train.device)
        # drop the last partial batch: batch statistics need a full batch
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            x, y = data.x_train[idx], data.y_train[idx]
            if data.flip:
                mask = torch.rand(len(x), generator=generator) < 0.5
                mask = mask.to(x.device).view(-1, 1, 1, 1)
                x = torch.where(mask, x.flip(3), x)
            yield x, y, epoch
        epoch += 1
