"""Order-invariant point geometry and three spatial attention gates per U-Net."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def geometry(points, h, w):
    """Build Bx6xHxW fields from native, zero-based (x, y) endpoints."""
    if points.ndim != 3 or points.shape[-1] != 2:
        raise ValueError("expected B x N x 2 coordinates")
    p = points.float()
    if p.shape[1] != 2:
        return p.new_zeros((len(p), 6, h, w))
    valid = (torch.isfinite(p).all((1, 2)) & (p >= 0).all((1, 2))
             & (p[..., 0] < w).all(1) & (p[..., 1] < h).all(1))
    p = torch.where(valid[:, None, None], p, 0.)
    a, b = p.unbind(1)
    length = (b - a).norm(dim=1)
    valid = valid & (length > 0)
    axis = (b - a) / torch.where(valid, length, 1.)[:, None]
    ex, ey = axis[:, 0, None, None], axis[:, 1, None, None]
    x = torch.arange(w, device=p.device, dtype=p.dtype)[None, None, :]
    y = torch.arange(h, device=p.device, dtype=p.dtype)[None, :, None]

    def distance(point):
        return torch.hypot(x - point[:, 0, None, None], y - point[:, 1, None, None])

    da, db = distance(a), distance(b)
    cx = x - p[..., 0].mean(1)[:, None, None]
    cy = y - p[..., 1].mean(1)[:, None, None]
    s = math.hypot(w - 1, h - 1)
    planes = torch.stack((torch.minimum(da, db) / s, torch.maximum(da, db) / s,
                          (cx * ex + cy * ey).abs() / s, (cx * ey - cy * ex).abs() / s,
                          (length[:, None, None] / s).expand_as(da), torch.ones_like(da)), 1)
    return torch.where(valid[:, None, None, None], planes, 0.)


class SpatialGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.image = nn.Conv2d(channels, 8, 1)
        self.prompt = nn.Conv2d(6, 8, 1)
        self.score = nn.Conv2d(8, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, x, prior):
        size = x.shape[-2:]
        m = prior if prior.shape[-2:] == size else F.adaptive_avg_pool2d(prior, size)
        logits = self.score(F.leaky_relu(self.image(x) + self.prompt(m)))
        # 2*sigmoid(0)=1. An absent prompt must leave even a trained gate neutral.
        gain = 1 + m[:, 5:6, :1, :1].to(logits.dtype) * (2 * logits.sigmoid() - 1)
        return x * gain
