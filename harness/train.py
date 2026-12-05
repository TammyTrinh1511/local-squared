"""Run one trial: train one network with one learning rule for a fixed time.

    python -m harness.train --rule rules/local_ce.py --dataset cifar10 --budget 120

Locality is enforced here, not trusted to the rule. Each block receives a
detached input, its loss is backpropagated immediately, and its graph is
freed before the next block runs. No gradient can cross a block boundary,
whatever the rule computes. `--rule bp` is the end-to-end reference.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
import traceback
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from harness.data import load_data, train_batches
from harness.meters import GpuEnergyMeter, peak_memory_mb, reset_peak_memory, smi_index
from harness.model import LocalNet

DEFAULT_HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}
HPARAM_BOUNDS = {"lr": (1e-5, 1.0), "weight_decay": (0.0, 0.1), "batch_size": (16, 1024)}
WARMUP = 0.03      # fraction of the budget spent on linear warm-up
CHECK_EVERY = 50   # steps between divergence checks


class RuleError(Exception):
    """The rule broke its contract (see rules/README.md)."""


def load_rule(path: str):
    spec = importlib.util.spec_from_file_location("rule", path)
    if spec is None or spec.loader is None:
        raise RuleError(f"cannot load rule file {path!r}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "block_loss", None)):
        raise RuleError("rule file must define block_loss(l, h, y, aux, ctx)")
    return module


def resolve_hparams(rule, config) -> dict:
    hp = dict(DEFAULT_HPARAMS)
    hp.update(getattr(rule, "HPARAMS", None) or {})
    hp.update({k: v for k, v in (config or {}).items() if k in DEFAULT_HPARAMS})
    for k, (lo, hi) in HPARAM_BOUNDS.items():
        hp[k] = min(max(float(hp[k]), lo), hi)
    hp["batch_size"] = int(hp["batch_size"])
    return hp


def lr_scale(progress: float) -> float:
    """Linear warm-up, then cosine decay to zero at the end of the budget."""
    warm = min(progress / WARMUP, 1.0)
    return warm * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def accuracy(model, x, y, batch_size=1000) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), batch_size):
        correct += (model(x[i:i + batch_size]).argmax(1) == y[i:i + batch_size]).sum().item()
    model.train()
    return correct / len(x)


def local_step(model, rule, auxes, x, y, ctx, loss_sums):
    """One training step in which every block learns from its own loss."""
    if getattr(rule, "NEEDS_GLOBAL_ERROR", False):
        # A forward pass without gradients gives the output error that
        # feedback-alignment style rules broadcast to every block.
        with torch.no_grad():
            ctx.global_error = F.softmax(model(x), dim=1) - ctx.y_onehot
    h = x
    for l, block in enumerate(model.blocks):
        h = block(h.detach())                      # <- the locality boundary
        loss = rule.block_loss(l, h, y, auxes[l], ctx)
        if not (torch.is_tensor(loss) and loss.dim() == 0):
            raise RuleError(f"block_loss must return a scalar tensor (block {l})")
        if not loss.requires_grad:
            raise RuleError(f"block_loss does not depend on h (block {l})")
        loss.backward()                            # graph of block l is freed here
        loss_sums[l] += loss.detach()
    head_loss = F.cross_entropy(model.head(h.detach()), y)
    head_loss.backward()
    loss_sums[-1] += head_loss.detach()


def bp_step(model, x, y, loss_sums):
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    loss_sums[-1] += loss.detach()


def run_trial(rule_path: str, dataset: str = "cifar10", arch: str = "conv",
              budget_s: float = 120.0, seed: int = 0, device: str = "cpu",
              config: dict | None = None, final: bool = False,
              data_dir: str = "data", max_steps: int | None = None) -> dict:
    """Train for `budget_s` seconds of wall-clock time and score the result.

    The test set is only evaluated when `final` is true.
    """
    t_start = time.perf_counter()
    is_bp = rule_path == "bp"
    rule = None if is_bp else load_rule(rule_path)
    if rule is not None and config and isinstance(getattr(rule, "CONFIG", None), dict):
        rule.CONFIG.update(config)
    hp = resolve_hparams(rule, config)

    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    data = load_data(dataset, device, data_dir)
    model = LocalNet(data.in_shape, data.n_classes, arch).to(device)
    n_blocks = len(model.blocks)

    auxes = [None] * n_blocks
    if rule is not None and callable(getattr(rule, "make_aux", None)):
        auxes = [rule.make_aux(l, shape, data.n_classes)
                 for l, shape in enumerate(model.feat_shapes)]
    aux_modules = nn.ModuleList([a for a in auxes if a is not None]).to(device)

    params = [p for p in list(model.parameters()) + list(aux_modules.parameters())
              if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["weight_decay"])
    batches = train_batches(data, hp["batch_size"], torch.Generator().manual_seed(seed))
    ctx = SimpleNamespace(n_classes=data.n_classes, n_blocks=n_blocks,
                          config=getattr(rule, "CONFIG", {}) if rule else {},
                          y_onehot=None, global_error=None, step=0, progress=0.0)

    loss_sums = torch.zeros(n_blocks + 1, device=device)
    last_losses, window = None, 0
    step, epoch, status = 0, 0, "ok"
    reset_peak_memory(device)
    model.train()
    with GpuEnergyMeter(smi_index(device)) as meter:
        t0 = time.perf_counter()
        while True:
            progress = (time.perf_counter() - t0) / budget_s
            if max_steps is not None:
                progress = max(progress, step / max_steps)
            if progress >= 1.0:
                break
            x, y, epoch = next(batches)
            for group in opt.param_groups:
                group["lr"] = hp["lr"] * lr_scale(progress)
            opt.zero_grad(set_to_none=True)
            if is_bp:
                bp_step(model, x, y, loss_sums)
            else:
                ctx.y_onehot = F.one_hot(y, data.n_classes).float()
                ctx.step, ctx.progress = step, progress
                local_step(model, rule, auxes, x, y, ctx, loss_sums)
            opt.step()
            step += 1
            window += 1
            if window == CHECK_EVERY:
                if not torch.isfinite(loss_sums).all():
                    status = "diverged"
                    break
                last_losses, window = (loss_sums / CHECK_EVERY).tolist(), 0
                loss_sums.zero_()
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        train_time = time.perf_counter() - t0
    if status == "ok" and last_losses is None and window:
        last_losses = (loss_sums / window).tolist()   # run shorter than one window
    if last_losses is not None and not all(math.isfinite(v) for v in last_losses):
        status = "diverged"
    if status == "diverged":
        last_losses = None
    mem_mb, mem_kind = peak_memory_mb(device)

    result = {
        "status": status, "rule": rule_path, "dataset": dataset, "arch": arch,
        "budget_s": budget_s, "seed": seed, "device": str(device), "hparams": hp,
        "steps": step, "epochs": epoch + 1, "train_time_s": round(train_time, 3),
        "peak_mem_mb": round(mem_mb, 1), "mem_kind": mem_kind,
        "energy_wh": meter.energy_wh, "avg_power_w": meter.avg_power_w,
        "n_params_model": sum(p.numel() for p in model.parameters()),
        "n_params_aux": sum(p.numel() for p in aux_modules.parameters()),
        "block_losses": ([round(v, 4) for v in last_losses[:-1]]
                         if last_losses and not is_bp else None),
        "head_loss": round(last_losses[-1], 4) if last_losses else None,
        "val_acc": None, "test_acc": None,
    }
    if status == "ok":
        result["val_acc"] = accuracy(model, data.x_val, data.y_val)
        if final:
            result["test_acc"] = accuracy(model, data.x_test, data.y_test)
    result["total_time_s"] = round(time.perf_counter() - t_start, 3)
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rule", required=True, help="path to a rule file, or 'bp'")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist", "digits"])
    ap.add_argument("--arch", default="conv", choices=["conv", "mlp"])
    ap.add_argument("--budget", type=float, default=120.0, help="training seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--config", help="JSON file merged into the rule's CONFIG")
    ap.add_argument("--final", action="store_true", help="also report test accuracy")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--max-steps", type=int, help="stop after this many steps (smoke tests)")
    ap.add_argument("--out", help="write the result as JSON to this file")
    args = ap.parse_args(argv)

    config = None
    if args.config:
        with open(args.config) as f:
            config = json.load(f)
    try:
        result = run_trial(args.rule, args.dataset, args.arch, args.budget, args.seed,
                           args.device, config, args.final, args.data_dir, args.max_steps)
    except Exception as e:  # a broken rule is a result, not a crash
        tail = traceback.format_exc().strip().splitlines()[-6:]
        result = {"status": "error", "rule": args.rule, "seed": args.seed,
                  "error": f"{type(e).__name__}: {e}", "traceback": tail,
                  "val_acc": None, "test_acc": None}
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
