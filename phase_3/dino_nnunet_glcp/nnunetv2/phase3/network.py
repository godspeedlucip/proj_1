"""Native PlainConvUNet with explicit Phase 3 feature contracts."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from contextlib import nullcontext

from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

from .config import SCHEMA_V2, Phase3Config, resolve_config
from .initialization import named_rng
from .planning import quarter_skip_stage, validate_phase3_plans
from .fusion import BottleneckFusion, DecoderGuidedFusion, QuarterSkipFusion
from .glcp import GLCPRefinement, GLCPTrainingOutput
from .swin_prior import SwinPriorEncoder
from .tubular import TubularEnhancement


class Phase3Network(nn.Module):
    def __init__(self, plans_manager, configuration_manager, config: Phase3Config,
                 enable_deep_supervision: bool = True):
        super().__init__()
        self.config = config
        with named_rng(config.seed, "cnn"):
            native = get_network_from_plans(
                configuration_manager.network_arch_class_name,
                configuration_manager.network_arch_init_kwargs,
                configuration_manager.network_arch_init_kwargs_req_import,
                input_channels=1, output_channels=2, allow_init=True,
                deep_supervision=enable_deep_supervision,
            )
        self.encoder = native.encoder
        self.decoder = native.decoder
        self.prior = None
        self.bottleneck = None
        self.skip_fusions = nn.ModuleDict()
        self.tubular = None
        self.glcp = None
        if config.schema_version == SCHEMA_V2:
            if config.prior_kind == "3dino":
                from .dino_prior import DinoPriorEncoder

                self.prior = DinoPriorEncoder(config.seed)
            elif config.prior_kind == "swin":
                with named_rng(config.seed, "prior"):
                    self.prior = SwinPriorEncoder(execute_through="layers1")
                self.prior.requires_grad_(False).eval()
            if self.prior is not None:
                level, channels = quarter_skip_stage(configuration_manager.network_arch_init_kwargs)
                with named_rng(config.seed, f"fusion.scale{level}.quarter"):
                    self.skip_fusions[str(level)] = QuarterSkipFusion(
                        channels, config.prior.channels, config.fusion.mode)
        elif config.swin.enabled:
            with named_rng(config.seed, "prior"):
                self.prior = SwinPriorEncoder(execute_through=config.swin.execute_through)
            self.prior.requires_grad_(False).eval()
            channels = tuple(config.cnn.channels)
            if config.fusion.bottleneck_enabled:
                with named_rng(config.seed, "fusion.scale4"):
                    self.bottleneck = BottleneckFusion(384, channels[4])
            for level, swin_channels in ((2, 96), (3, 192)):
                with named_rng(config.seed, f"fusion.scale{level}"):
                    self.skip_fusions[str(level)] = DecoderGuidedFusion(
                        swin_channels, channels[level],
                        decoder_conditioning=config.fusion.decoder_conditioning)
            for module in ([self.bottleneck] if self.bottleneck is not None else []) + list(self.skip_fusions.values()):
                module.alpha.data.fill_(config.fusion.alpha_init)
        if config.tubular.enabled:
            with named_rng(config.seed, "tubular"):
                self.tubular = TubularEnhancement(num_classes=2)
        if config.glcp_enabled:
            channels = configuration_manager.network_arch_init_kwargs["features_per_stage"][0]
            with named_rng(config.seed, "glcp"):
                self.glcp = GLCPRefinement(channels, config.glcp.refine_channels)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.prior is not None and self.config.prior_kind == "swin":
            self.prior.eval()
        return self

    def encode_cnn(self, data: Tensor) -> list[Tensor]:
        if data.ndim != 5 or data.shape[1] != 2:
            raise ValueError("Phase 3 network requires [B,2,D,H,W] input")
        return self.encoder(data[:, :1])

    def _prior_features(self, data: Tensor) -> dict[int, Tensor]:
        if self.prior is None:
            return {}
        if not torch.isfinite(data[:, 1:2]).all():
            raise ValueError("Prior intensity view must be finite")
        needs_grad = data.requires_grad or any(p.requires_grad for p in self.prior.parameters())
        with nullcontext() if needs_grad else torch.no_grad():
            features = self.prior(data[:, 1:2])
        if self.config.schema_version == SCHEMA_V2 and self.config.prior_kind == "swin":
            return {4: features[1]}
        return features

    def decode_cnn(self, skips: list[Tensor], prior: dict[int, Tensor] | None = None, *,
                   return_glcp_aux: bool = False) -> Tensor | list[Tensor] | GLCPTrainingOutput:
        if return_glcp_aux and self.glcp is None:
            raise ValueError("GLCP auxiliary output requires a GLCP network")
        prior = prior or {}
        current = self.bottleneck(skips[-1], prior[3]) if self.bottleneck is not None else skips[-1]
        outputs = []
        for stage_index, stage in enumerate(self.decoder.stages):
            up = self.decoder.transpconvs[stage_index](current)
            level = 3 - stage_index
            skip = skips[-(stage_index + 2)]
            if str(level) in self.skip_fusions:
                module = self.skip_fusions[str(level)]
                if self.config.schema_version == SCHEMA_V2:
                    external = prior[4]
                    # The official adapter can keep FP32 while the CNN uses AMP.
                    if torch.is_autocast_enabled() or (skip.device.type == "cpu" and torch.is_autocast_cpu_enabled()):
                        external = external.to(dtype=skip.dtype)
                    try:
                        skip = module(skip, external)
                    except ValueError as exc:
                        raise ValueError(f"Phase 3 plans stride-4 skip stage {level}: {exc}") from exc
                else:
                    skip = module(skip, prior[level - 1], up)
            current = torch.cat((up, skip), dim=1)
            current = stage(current)
            if self.decoder.deep_supervision:
                outputs.append(self.decoder.seg_layers[stage_index](current))
            elif stage_index == len(self.decoder.stages) - 1:
                outputs.append(self.decoder.seg_layers[-1](current))
        outputs.reverse()
        initial = outputs[0]
        if self.glcp is not None:
            outputs[0], skeleton, discontinuity = self.glcp(current, initial)
        elif self.tubular is not None:
            outputs[0] = self.tubular(initial)
        segmentation = outputs if self.decoder.deep_supervision else outputs[0]
        if return_glcp_aux:
            return GLCPTrainingOutput(segmentation, initial, skeleton, discontinuity)
        return segmentation

    def forward(self, data: Tensor, *, return_glcp_aux: bool = False) -> Tensor | list[Tensor] | GLCPTrainingOutput:
        skips = self.encode_cnn(data)
        return self.decode_cnn(skips, self._prior_features(data), return_glcp_aux=return_glcp_aux)

    def fusion_telemetry(self) -> dict:
        modules = dict(self.skip_fusions.items())
        if self.bottleneck is not None:
            modules["4"] = self.bottleneck
        return {name: dict(module.telemetry, gradients={key: (
            float(param.grad.detach().float().norm()) if param.grad is not None else None)
            for key, param in module.named_parameters()}) for name, module in modules.items()}

    def set_deep_supervision(self, enabled: bool) -> None:
        self.decoder.deep_supervision = bool(enabled)

    def compute_conv_feature_map_size(self, input_size):
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(input_size)


def build_phase3_network(plans_manager, configuration_manager,
                         num_input_channels: int, num_output_channels: int,
                         enable_deep_supervision: bool = True) -> Phase3Network:
    validate_phase3_plans(plans_manager.plans)
    if (num_input_channels, num_output_channels) != (2, 2):
        raise ValueError("Phase 3 requires two input views and two class logits")
    if configuration_manager.data_identifier != plans_manager.get_configuration("3d_fullres").data_identifier:
        raise ValueError("Phase 3 requires its own 3d_fullres configuration")
    config = resolve_config(plans_manager.plans["phase3"]["config"])
    return Phase3Network(plans_manager, configuration_manager, config, enable_deep_supervision)
