"""Pointwise, zero-residual-initialized feature fusion."""
import torch
from torch import nn


def check_same_grid(actual, reference):
    if (not isinstance(actual, torch.Tensor) or actual.shape != reference.shape
            or actual.dtype != reference.dtype or actual.device != reference.device):
        raise ValueError("Fusion tensors must share shape, dtype and device")


def initialize_convolutions(module):
    if isinstance(module, nn.Conv3d):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class _Fusion(nn.Module):
    def __init__(self, swin_channels, unet_channels, multiplier):
        super().__init__()
        self.align = nn.Conv3d(swin_channels, unet_channels, 1, bias=True)
        self.gate = nn.Sequential(nn.Conv3d(multiplier*unet_channels, max(unet_channels//4,16), 1),
                                  nn.ReLU(), nn.Conv3d(max(unet_channels//4,16), unet_channels, 1))
        self.alpha = nn.Parameter(torch.zeros(()))
        self.apply(initialize_convolutions)
        nn.init.zeros_(self.gate[2].weight)
        nn.init.zeros_(self.gate[2].bias)
        self.telemetry = {}

    def _forward(self, feature, prior, up=None):
        if prior.ndim != 5 or prior.shape[0] != feature.shape[0] or prior.shape[2:] != feature.shape[2:]:
            raise ValueError('Fusion features must cover the same spatial grid')
        aligned = self.align(prior)
        check_same_grid(aligned, feature)
        parts = (feature, aligned) if up is None else (feature, aligned, up)
        gate = torch.sigmoid(self.gate(torch.cat(parts, dim=1)))
        beta = torch.tanh(self.alpha).to(feature.dtype)
        residual = beta * gate * aligned
        with torch.no_grad():
            self.telemetry = {'beta': float(beta), 'gate_mean': float(gate.float().mean()),
                              'gate_saturation_fraction': float(((gate < .01) | (gate > .99)).float().mean()),
                              'residual_ratio': float(residual.float().norm() / (feature.float().norm()+1e-8))}
        return feature + residual


class BottleneckFusion(_Fusion):
    def __init__(self, swin_channels=384, unet_channels=256):
        super().__init__(swin_channels, unet_channels, 2)

    def forward(self, feature, prior):
        return self._forward(feature, prior)


class DecoderGuidedFusion(_Fusion):
    def __init__(self, swin_channels, unet_channels, *, decoder_conditioning):
        super().__init__(swin_channels, unet_channels, 3)
        self.decoder_conditioning = decoder_conditioning

    def forward(self, feature, prior, up):
        check_same_grid(up, feature)
        return self._forward(feature, prior, up if self.decoder_conditioning else torch.zeros_like(up))


class QuarterSkipFusion(nn.Module):
    """Calibrated residual (DINO-3DRA eq. 2) or direct concat ablation."""

    def __init__(self, cnn_channels: int, prior_channels: int, mode: str):
        super().__init__()
        if mode not in ("dino3dra_eq2", "concat"):
            raise ValueError(f"Unsupported quarter fusion: {mode}")
        self.cnn_channels = cnn_channels
        self.prior_channels = prior_channels
        self.mode = mode
        self.mix = nn.Conv3d(cnn_channels + prior_channels, cnn_channels, 1, bias=False)
        self.gn_out = nn.GroupNorm(1, cnn_channels)
        self.gn_ext = nn.GroupNorm(1, prior_channels) if mode == "dino3dra_eq2" else None
        self.telemetry = {}

    def forward(self, skip: torch.Tensor, external: torch.Tensor) -> torch.Tensor:
        if (skip.ndim != 5 or external.ndim != 5
                or skip.shape[0] != external.shape[0] or skip.shape[2:] != external.shape[2:]
                or skip.dtype != external.dtype or skip.device != external.device
                or (skip.shape[1], external.shape[1]) != (self.cnn_channels, self.prior_channels)):
            raise ValueError(f"Quarter fusion grid/dtype/device/channel mismatch: {skip.shape} and {external.shape}")
        features = self.gn_ext(external) if self.gn_ext is not None else external
        mixed = torch.nn.functional.gelu(self.gn_out(self.mix(torch.cat((skip, features), dim=1))))
        if self.training:
            with torch.no_grad():
                skip_norm = float(skip.detach().float().norm())
                residual_norm = float(mixed.detach().float().norm())
                self.telemetry = {"skip_norm": skip_norm, "residual_norm": residual_norm,
                                  "residual_ratio": residual_norm / (skip_norm + 1e-8)}
        return skip + mixed if self.gn_ext is not None else mixed
