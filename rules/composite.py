"""A parameterized family of local rules, for the non-LLM search baselines.

loss = w_pred * local cross-entropy
     + w_sim  * similarity matching
     + w_good * channel-group goodness

Random search and TPE (search/run.py) pick the weights, the shape of the
auxiliary classifier and the optimizer settings. The values below are the
defaults; a trial's values arrive through --config and overwrite CONFIG.
"""
import torch.nn as nn
import torch.nn.functional as F

CONFIG = {"w_pred": 1.0, "w_sim": 0.0, "w_good": 0.0, "pool": 2, "aux_hidden": 0}


class AuxClassifier(nn.Module):
    def __init__(self, feat_shape, n_classes, pool, hidden):
        super().__init__()
        if len(feat_shape) == 3:
            pool = min(int(pool), feat_shape[-1])
            layers = [nn.AdaptiveAvgPool2d(pool), nn.Flatten()]
            dim = feat_shape[0] * pool * pool
        else:
            layers, dim = [], feat_shape[0]
        if hidden:
            layers += [nn.Linear(dim, int(hidden)), nn.ReLU()]
            dim = int(hidden)
        layers.append(nn.Linear(dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, h):
        return self.net(h)


def similarity(z):
    if z.dim() == 4:
        z = z.flatten(2).std(dim=2)
    z = z - z.mean(dim=1, keepdim=True)
    z = F.normalize(z, dim=1)
    return (z @ z.t()).clamp(-1, 1)


def class_goodness(h, n_classes):
    usable = h.shape[1] - h.shape[1] % n_classes
    return h[:, :usable].pow(2).reshape(h.shape[0], n_classes, -1).mean(dim=2)


def weights():
    w = [max(float(CONFIG[k]), 0.0) for k in ("w_pred", "w_sim", "w_good")]
    total = sum(w)
    return [1.0, 0.0, 0.0] if total <= 0 else [v / total for v in w]


def make_aux(l, feat_shape, n_classes):
    if weights()[0] == 0:
        return None
    return AuxClassifier(feat_shape, n_classes, CONFIG["pool"], CONFIG["aux_hidden"])


def block_loss(l, h, y, aux, ctx):
    w_pred, w_sim, w_good = weights()
    loss = 0.0
    if w_pred > 0:
        loss = loss + w_pred * F.cross_entropy(aux(h), y)
    if w_sim > 0:
        loss = loss + w_sim * F.mse_loss(similarity(h), similarity(ctx.y_onehot))
    if w_good > 0:
        loss = loss + w_good * F.cross_entropy(class_goodness(h, ctx.n_classes), y)
    return loss
