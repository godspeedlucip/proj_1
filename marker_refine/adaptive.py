"""Optional shape-aware forward for the 2D marker refiner, with existing weights.

The published 400_6 evaluation uses the original, hash-checked network.py.
Here only the residual model's local ROI may vary. The scout stays unchanged.
"""
import torch
from torch.nn import functional as F

from .network import ResidualUNet, image_features, marker_features


def adaptive_forward(net: ResidualUNet, batch, points, top, mode):
    """Return ROI logits and attenuation. Points are local (x, y) coordinates."""
    h, w = batch.shape[-2:]
    x, base, attenuation = image_features(batch, top)
    prior = marker_features(points, h, w, mode)
    skips = []
    for level, stage in enumerate(net.core.encoder.stages):
        x = stage(x)
        if level < len(net.condition):
            size = x.shape[-2:]
            p = prior if size == prior.shape[-2:] else F.adaptive_avg_pool2d(prior, size)
            gain, offset = net.condition[level](p).chunk(2, dim=1)
            if gain.shape != x.shape or offset.shape != x.shape:
                raise ValueError(f'Unexpected modulation shape at encoder level {level + 1}')
            x = x * (1. + gain.tanh()) + offset
        skips.append(x)

    decoder = net.core.decoder
    # A stride-2 convolution rounds an odd axis up. Trim the extra bottom/right
    # sample after upsampling, keeping the origin of the skip feature map fixed.
    for up, stage, skip in zip(decoder.transpconvs, decoder.stages, reversed(skips[:-1]), strict=True):
        x = up(x)
        sh, sw = skip.shape[-2:]
        x = stage(torch.cat((x[..., :sh, :sw], skip), dim=1))
    resid = decoder.seg_layers[-1](x).float()
    support = F.max_pool2d(batch[:, 1:2].float(), 5, 1, 2)
    return base + resid[:, :1], (attenuation + .01 * support * resid[:, 1:2]).clamp_min(0)
