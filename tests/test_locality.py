"""The claim the whole project rests on: no gradient crosses a block boundary."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from harness.model import LocalNet
from harness.train import RuleError, bp_step, local_step


def reachable_parameters(tensor):
    """All parameters that autograd can reach from `tensor`."""
    seen, found, stack = set(), set(), [tensor.grad_fn]
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if hasattr(node, "variable"):
            found.add(id(node.variable))
        stack.extend(fn for fn, _ in node.next_functions)
    return found


def setup(arch):
    torch.manual_seed(0)
    in_shape = (1, 8, 8)
    model = LocalNet(in_shape, 10, arch)
    x, y = torch.randn(16, *in_shape), torch.randint(0, 10, (16,))
    ctx = SimpleNamespace(n_classes=10, n_blocks=len(model.blocks),
                          y_onehot=F.one_hot(y, 10).float(), global_error=None,
                          step=0, progress=0.0, config={})
    return model, x, y, ctx, torch.zeros(len(model.blocks) + 1)


@pytest.mark.parametrize("arch", ["mlp", "conv"])
def test_block_output_only_reaches_its_own_parameters(arch):
    model, x, y, ctx, sums = setup(arch)
    seen = {}

    def spy(l, h, y, aux, ctx):
        seen[l] = reachable_parameters(h)
        return h.pow(2).mean()

    local_step(model, SimpleNamespace(block_loss=spy), [None] * ctx.n_blocks, x, y, ctx, sums)
    assert len(seen) == ctx.n_blocks
    for l, block in enumerate(model.blocks):
        assert seen[l] == {id(p) for p in block.parameters()}


@pytest.mark.parametrize("arch", ["mlp", "conv"])
def test_every_block_gets_a_gradient_from_its_own_loss(arch):
    model, x, y, ctx, sums = setup(arch)
    rule = SimpleNamespace(block_loss=lambda l, h, y, aux, ctx: h.pow(2).mean())
    local_step(model, rule, [None] * ctx.n_blocks, x, y, ctx, sums)
    for block in model.blocks:
        weight = next(block.parameters())
        assert weight.grad is not None and weight.grad.abs().sum() > 0


def test_backprop_reference_is_not_local():
    model, x, y, ctx, sums = setup("mlp")
    reach = reachable_parameters(model(x))
    assert reach == {id(p) for p in model.parameters()}
    bp_step(model, x, y, sums)
    assert next(model.blocks[0].parameters()).grad.abs().sum() > 0


def test_rule_cannot_push_gradient_into_an_earlier_block():
    model, x, y, ctx, sums = setup("mlp")
    stash = {}

    def cheat(l, h, y, aux, ctx):
        stash[l] = h
        if l == 0:
            return h.pow(2).mean()
        return h.pow(2).mean() + stash[0].sum()  # reaches back into block 0

    with pytest.raises(RuntimeError):
        local_step(model, SimpleNamespace(block_loss=cheat), [None] * ctx.n_blocks,
                   x, y, ctx, sums)


def test_loss_that_ignores_h_is_rejected():
    model, x, y, ctx, sums = setup("mlp")
    rule = SimpleNamespace(block_loss=lambda l, h, y, aux, ctx: torch.tensor(1.0))
    with pytest.raises(RuleError):
        local_step(model, rule, [None] * ctx.n_blocks, x, y, ctx, sums)
