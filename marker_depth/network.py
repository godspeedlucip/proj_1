"""nnU-Net v2 encoders and decoders with continuous path-length heads."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

from .prior import SpatialGate, geometry

SCALE = 1.9034916162490845  # mm, Dataset505 training maximum, not a clip limit
ARMS = tuple("TABCDEFGHJ")
NO_POINTS = frozenset("TAF")
DOUBLE = frozenset("DEFGHJ")
AUX = frozenset("CEFGHJ")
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
    def __init__(self, channels, concat):
        super().__init__()
        arch = architecture()
        self.core = get_network_from_plans(
            arch["network_class_name"], arch["arch_kwargs"], arch["_kw_requires_import"],
            channels + (6 if concat else 0), 1, deep_supervision=False)
        self.concat = concat
        self.gates = nn.ModuleList([] if concat else [SpatialGate(c) for c in WIDTHS[:3]])
        # Keep the upstream decoder, but expose its final feature map to the optional side head.
        decoder = self.core.decoder
        self.head = decoder.seg_layers[-1]
        decoder.seg_layers[-1] = nn.Identity()
        decoder.seg_layers.requires_grad_(False)

    def forward(self, x, prior):
        if self.concat:
            x = torch.cat([x, prior], dim=1)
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
    """forward returns only B x 1 x H x W nonnegative millimetres. No detector or ROI."""
    def __init__(self, arm="E", seed=4101):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        self.arm = arm
        # Independent streams preserve initialization across auxiliary-head ablations.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.initial = Stage(2, arm == "G")
            torch.random.default_generator.manual_seed(seed + 10000)
            self.refiner = Stage(3, arm == "G") if arm in DOUBLE else None
            if self.refiner is not None:
                nn.init.zeros_(self.refiner.head.weight)
                nn.init.zeros_(self.refiner.head.bias)
            torch.random.default_generator.manual_seed(seed + 20000)
            self.aux = nn.Conv2d(WIDTHS[0], 1, 1) if arm in AUX else None

    def _run(self, image, points, auxiliary):
        if image.ndim != 4 or image.shape[1] != 1 or min(image.shape[-2:]) < 32:
            raise ValueError("expected B x 1 x H x W with H,W >= 32")
        x = image.float()
        b, _, h, w = x.shape
        if self.arm in NO_POINTS or points is None:
            prior = x.new_zeros((b, 6, h, w))
        else:
            if points.shape[0] != b:
                raise ValueError("one marker pair per image required")
            prior = geometry(points.to(x.device), h, w)
        std, mean = torch.std_mean(x, dim=(-2, -1), correction=0, keepdim=True)
        x = torch.cat([x, (x - mean) / std.clamp_min(1e-6)], dim=1)
        # 1056 is divisible by 16. Only pad nonstandard test frames, never resize.
        pad = (0, -w % 16, 0, -h % 16)
        if any(pad):
            x, prior = [F.pad(t, pad, mode="replicate") for t in (x, prior)]
        initial, features = self.initial(x, prior)
        aux = None
        if auxiliary and self.aux is not None:
            aux = self.aux(features).float()[..., :h, :w]
        del features
        raw = initial
        if self.refiner is not None:
            delta, _ = self.refiner(torch.cat([x, initial], dim=1), prior)
            raw = delta if self.arm == "J" else initial + delta
        return Predictions(raw[..., :h, :w], initial[..., :h, :w], aux)

    def training_outputs(self, image, points=None):
        return self._run(image, points, True)

    def forward(self, image, points=None):
        return self._run(image, points, False).raw.clamp_min(0) * SCALE
