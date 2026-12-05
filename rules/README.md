# The rule contract

A rule is a Python file. The harness imports it and calls it; the rule never
touches the model, the optimizer or the data.

```python
HPARAMS = {"lr": 2e-3, "weight_decay": 5e-4, "batch_size": 128}   # optional
NEEDS_GLOBAL_ERROR = False                                      # optional
CONFIG = {}                                                     # optional

def make_aux(l, feat_shape, n_classes):      # optional
    """Extra trainable parameters for block l, as an nn.Module, or None."""

def block_loss(l, h, y, aux, ctx):           # required
    """One scalar loss for block l."""
```

| Argument | Meaning |
|---|---|
| `l` | Block index, 0 is closest to the input |
| `h` | Output of block `l`: `(batch, C, H, W)` or `(batch, features)` |
| `y` | Integer labels, `(batch,)` |
| `aux` | What `make_aux` returned for this block |
| `ctx.n_classes`, `ctx.n_blocks` | Sizes |
| `ctx.y_onehot` | Float one-hot labels |
| `ctx.progress`, `ctx.step` | Fraction of the time budget used; step counter |
| `ctx.global_error` | Softmax output minus one-hot, detached. Only if `NEEDS_GLOBAL_ERROR` |
| `ctx.config` | The rule's `CONFIG`, after `--config` overrides |

## What the harness guarantees

For every training step and every block, in order:

1. `h = block(h_previous.detach())`
2. `loss = rule.block_loss(l, h, y, aux, ctx)`
3. `loss.backward()`, which frees the graph of this block

Then the readout on top of the last block is trained with cross-entropy on
detached features, and one optimizer step updates everything.

Consequences:

- The gradient of a block's loss reaches that block's parameters and its
  `aux` module, and nothing else.
- A rule that keeps `h` from an earlier block and uses it in a later loss
  raises an error, because that graph is already freed.
- Activations are kept for one block at a time, not for the whole network,
  which is where the memory saving over backprop comes from.
- Auxiliary modules are not part of the network at test time. Predictions
  always come from the readout on the last block.

`HPARAMS` are clipped to safe ranges (`harness/train.py`). The learning rate
follows a warm-up and cosine schedule over the time budget.

## Try a rule

```bash
python -m harness.train --rule rules/local_ce.py --dataset digits --arch mlp --budget 5
```
