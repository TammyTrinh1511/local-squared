# Research program

This file is the agent's brief. It is sent to the LLM with every proposal.
Edit it to steer the search; the Python code does not need to change.

## Goal

Find a local learning rule that reaches the highest validation accuracy when
a small network is trained for a fixed amount of time. Training is limited by
time, not by steps: a loss that is expensive to compute gets fewer updates.

## What you edit

One file, `rule.py`, with this contract:

```python
HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}   # optional

def make_aux(l, feat_shape, n_classes):
    """Optional. Return an nn.Module with extra trainable parameters for
    block l (for example a small classifier), or None."""

def block_loss(l, h, y, aux, ctx):
    """Required. Return one scalar loss for block l."""
```

- `l`: index of the block, 0 is closest to the input.
- `h`: output of block l for the batch. Shape `(batch, channels, height, width)`
  for conv blocks or `(batch, features)` for fully connected blocks.
  `feat_shape` in `make_aux` is that shape without the batch dimension.
- `y`: integer class labels, shape `(batch,)`.
- `aux`: whatever `make_aux` returned for this block.
- `ctx.n_classes`, `ctx.n_blocks`, `ctx.y_onehot` (float one-hot labels),
  `ctx.progress` (0 at the start of training, 1 at the end), `ctx.step`.

The final classifier on top of the last block is trained by the harness.
Your rule only shapes the features of each block.

Optional: set `NEEDS_GLOBAL_ERROR = True` at the top of the file to receive
`ctx.global_error`, the network's output error for the batch (softmax output
minus one-hot labels, shape `(batch, n_classes)`, no gradient). This costs
one extra forward pass per step.

## Rules of the game

- Only `import math`, `torch`, `torch.nn`, `torch.nn.functional`.
- The loss must depend on `h`. Do not call `.backward()` or build optimizers.
- Do not read or write files and do not use the network.
- Gradients cannot leave a block. A loss that tries to reach another block's
  activations will crash.
- Keep the file under 150 lines and return the complete file every time.

## Directions worth trying

- Mix several local objectives (classification, similarity between examples
  of the same class, contrastive terms, goodness of class-specific channels).
- Change the auxiliary classifier: pooling size, a hidden layer, dropout.
- Use different losses or loss weights at different depths (`l`).
- Schedule a loss weight with `ctx.progress`.
- Regularize the features: label smoothing, decorrelation, sparsity.
- Tune `HPARAMS`, but prefer changes to the rule itself.
