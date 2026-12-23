"""Losses in normalized length units. No threshold is applied to the predicted depth."""
import torch
from torch.nn import functional as F
from .network import AUX, DOUBLE, SCALE


def balanced(error, region):
    def region_mean(mask):
        return (error * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)
    return (region_mean(region) + region_mean(~region)).mean() / 2


def edges(error, fg):
    dx = error.diff(dim=-1).abs()
    dy = error.diff(dim=-2).abs()
    mx = fg[..., 1:] | fg[..., :-1]
    my = fg[..., 1:, :] | fg[..., :-1, :]
    count = mx.sum((1, 2, 3)) + my.sum((1, 2, 3))
    return (((dx*mx).sum((1, 2, 3)) + (dy*my).sum((1, 2, 3))) / count.clamp_min(1)).mean()


def objective(out, depth_mm, arm):
    z = depth_mm.float() / SCALE
    fg = z > 0
    error = out.raw.float() - z
    reg = error.abs().mean() if arm == "T" else balanced(error.abs(), fg)
    init = aux = grad = reg.new_zeros(())
    if arm in DOUBLE:
        init = balanced((out.initial.float() - z).abs(), fg)
    if arm in AUX:
        y = fg.float()
        logit = out.aux.float()
        bce = balanced(F.binary_cross_entropy_with_logits(logit, y, reduction="none"), fg)
        p = logit.sigmoid()
        axes = (1, 2, 3)
        dice = (2 * (p*y).sum(axes) + 1) / (p.sum(axes) + y.sum(axes) + 1)
        aux = (bce + 1 - dice.mean()) * .5
    if arm == "H":
        grad = edges(error, fg)
    return dict(loss=reg + .5*init + .1*aux + .1*grad, reg=reg, initial=init, mask=aux, grad=grad)
