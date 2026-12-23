"""Full-frame stent segmentation guided by two marker coordinates.

Requires torch >= 2.3, nnunetv2 == 2.6.2 and dynamic-network-architectures == 0.4.4.
Input is a raw B x 1 x H x W projection and B x 2 x 2 zero-based (x, y) points.
Use DepthNet.segment for the foreground mask and forward for path length in mm.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

from .prior import SpatialGate, geometry

SCALE = 1.9034916162490845  # mm, Dataset505 training maximum, not a clip limit
MASK_THRESHOLD_MM = 0.10
WIDTHS = (24, 48, 96, 160, 192)


def architecture():
    """The project's five-stage 400_6 architecture, now operating on full frames."""
    return dict(
        network_class_name="dynamic_network_architectures.architectures.unet.PlainConvUNet",
        arch_kwargs=dict(
            n_stages=5, features_per_stage=list(WIDTHS), conv_op="torch.nn.modules.conv.Conv2d",
            kernel_sizes=[[3, 3]] * 5, strides=[[1, 1]] + [[2, 2]] * 4,
            n_conv_per_stage=[2] * 5, n_conv_per_stage_decoder=[2] * 4, conv_bias=True,
            norm_op="torch.nn.modules.instancenorm.InstanceNorm2d",
            norm_op_kwargs=dict(eps=1e-5, affine=True), dropout_op=None, dropout_op_kwargs=None,
            nonlin="torch.nn.LeakyReLU", nonlin_kwargs=dict(inplace=True)),
        _kw_requires_import=["conv_op", "norm_op", "dropout_op", "nonlin"])


class Stage(nn.Module):
    def __init__(self, channels):
        super().__init__()
        arch = architecture()
        self.core = get_network_from_plans(
            arch["network_class_name"], arch["arch_kwargs"], arch["_kw_requires_import"],
            channels, 1, deep_supervision=False)
        self.gates = nn.ModuleList([SpatialGate(c) for c in WIDTHS[:3]])
        # Keep the upstream decoder, but expose its final feature map to the optional side head.
        decoder = self.core.decoder
        self.head = decoder.seg_layers[-1]
        decoder.seg_layers[-1] = nn.Identity()
        decoder.seg_layers.requires_grad_(False)

    def forward(self, x, prior):
        skips = []
        for i, layer in enumerate(self.core.encoder.stages):
            x = layer(x)
            if i < len(self.gates):
                x = self.gates[i](x, prior)
            skips.append(x)
        features = self.core.decoder(skips)
        return self.head(features).float(), features


class Predictions(NamedTuple):
    raw: torch.Tensor
    initial: torch.Tensor
    aux: torch.Tensor | None


class DepthNet(nn.Module):
    """Initial nnU-Net and signed residual nnU-Net with shared marker geometry."""

    def __init__(self, seed=4101):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.initial = Stage(2)
            torch.random.default_generator.manual_seed(seed + 10000)
            self.refiner = Stage(3)
            nn.init.zeros_(self.refiner.head.weight)
            nn.init.zeros_(self.refiner.head.bias)
            torch.random.default_generator.manual_seed(seed + 20000)
            self.aux = nn.Conv2d(WIDTHS[0], 1, 1)

    def _run(self, image, points, auxiliary):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 32:
            raise ValueError("expected B x 1 x H x W with H,W >= 32")
        x = image.float()
        b, _, h, w = x.shape
        if points is None or points.shape != (b, 2, 2):
            raise ValueError("expected two (x, y) markers per image, shape B x 2 x 2")
        prior = geometry(points.to(x.device), h, w)
        std, mean = torch.std_mean(x, dim=(-2, -1), correction=0, keepdim=True)
        x = torch.cat([x, (x - mean) / std.clamp_min(1e-6)], dim=1)
        # The native 1056 x 1056 frames require no padding.
        pad = (0, -w % 16, 0, -h % 16)
        if any(pad):
            x, prior = [F.pad(t, pad, mode="replicate") for t in (x, prior)]
        initial, features = self.initial(x, prior)
        aux = self.aux(features).float()[..., :h, :w] if auxiliary else None
        del features
        delta, _ = self.refiner(torch.cat([x, initial], dim=1), prior)
        raw = initial + delta
        return Predictions(raw[..., :h, :w], initial[..., :h, :w], aux)

    def training_outputs(self, image, points):
        """Return normalized final and initial lengths and the auxiliary mask logits."""
        return self._run(image, points, True)

    def forward(self, image, points):
        """Return nonnegative path length in millimetres at the original resolution."""
        return self._run(image, points, False).raw.clamp_min(0) * SCALE

    def segment(self, image, points):
        """Return a B x 1 x H x W boolean foreground mask including the markers."""
        return self(image, points) >= MASK_THRESHOLD_MM
