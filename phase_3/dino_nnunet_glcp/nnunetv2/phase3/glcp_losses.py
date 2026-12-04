"""Full-resolution auxiliary, consistency and local refinement losses."""

from dataclasses import dataclass, replace
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from .glcp import GLCPTrainingOutput
from .glcp_targets import build_glcp_targets
from .losses import LossBreakdown, MaskedForegroundDiceBCE, Phase3CompositeLoss


@dataclass
class GLCPLossBreakdown(LossBreakdown):
    initial_ce: Tensor
    skeleton_loss: Tensor
    discontinuity_loss: Tensor
    consistency_loss: Tensor
    local_ce: Tensor
    discontinuity_sample_count: int
    target_seconds: float

    def diagnostics(self) -> dict[str, float | int]:
        return {
            "initial_ce": float(self.initial_ce.detach()),
            "skeleton_loss": float(self.skeleton_loss.detach()),
            "discontinuity_loss": float(self.discontinuity_loss.detach()),
            "consistency_loss": float(self.consistency_loss.detach()),
            "local_ce": float(self.local_ce.detach()),
            "discontinuity_sample_count": self.discontinuity_sample_count,
            "target_seconds": self.target_seconds,
        }


def balanced_local_ce(logits: Tensor, target: Tensor, region: Tensor) -> Tensor:
    labels = target[:, 0].long().masked_fill(~region[:, 0], 2)
    voxel_ce = F.cross_entropy(logits.float(), labels, reduction="none", ignore_index=2).flatten(1)
    class_means, class_present = [], []
    for label in (0, 1):
        mask = labels.flatten(1) == label
        counts = mask.sum(1)
        class_means.append(voxel_ce.masked_fill(~mask, 0).sum(1) / counts.clamp_min(1))
        class_present.append(counts > 0)
    class_count = class_present[0].int() + class_present[1].int()
    sample_means = (class_means[0] + class_means[1]) / class_count.clamp_min(1)
    return sample_means.sum() / (class_count > 0).sum().clamp_min(1)


def skeleton_consistency(initial_logits: Tensor, skeleton_logits: Tensor, initial_skeleton: Tensor,
                         valid: Tensor) -> Tensor:
    initial = initial_logits.float().softmax(dim=1)
    background = initial.new_tensor([1, 0]).view(1, 2, 1, 1, 1)
    q = torch.where(initial_skeleton, initial, background).clamp_min(1e-6)
    p = skeleton_logits.float().softmax(dim=1).clamp_min(1e-6)
    q = q / q.sum(dim=1, keepdim=True)
    p = p / p.sum(dim=1, keepdim=True)
    log_q, log_p = q.log(), p.log()
    divergence = q.detach() * (log_q.detach() - log_p) + p.detach() * (log_p.detach() - log_q)
    eligible = initial_skeleton.flatten(1).any(1).view(-1, 1, 1, 1, 1)
    selected = valid & eligible
    return divergence.sum(dim=1, keepdim=True).masked_fill(~selected, 0).sum() / selected.sum().clamp_min(1)


class GLCPCompositeLoss(Phase3CompositeLoss):
    def __init__(self, config):
        super().__init__(config)
        self.auxiliary_segmentation = MaskedForegroundDiceBCE()

    def breakdown(self, outputs: GLCPTrainingOutput, targets: Tensor | list[Tensor]) -> GLCPLossBreakdown:
        base = super().breakdown(outputs.segmentation, targets)
        label = targets[0] if isinstance(targets, (list, tuple)) else targets
        if label.ndim == 4:
            label = label[:, None]
        final = outputs.segmentation[0] if isinstance(outputs.segmentation, (list, tuple)) else outputs.segmentation
        cfg = self.config.glcp
        start = perf_counter()
        mined = build_glcp_targets(
            outputs.initial_logits, label, self.config.normalization.spacing_mm,
            endpoint_match_mm=cfg.endpoint_match_mm, endpoint_margin_mm=cfg.endpoint_margin_mm,
            cluster_radius_mm=cfg.cluster_radius_mm, window_side_mm=cfg.window_side_mm,
        )
        target_seconds = perf_counter() - start
        with torch.autocast(device_type=final.device.type, enabled=False):
            initial_ce = F.cross_entropy(outputs.initial_logits.float(), label[:, 0].long(),
                                         ignore_index=2, reduction="sum") / mined.valid.sum().clamp_min(1)
            skeleton_loss = self.auxiliary_segmentation(
                outputs.skeleton_logits.float(), mined.skeleton.to(torch.uint8).masked_fill(~mined.valid, 2),
            ).total
            discontinuity_loss = self.auxiliary_segmentation(
                outputs.discontinuity_logits.float(),
                mined.discontinuity.to(torch.uint8).masked_fill(~mined.valid, 2),
            ).total
            consistency = skeleton_consistency(outputs.initial_logits, outputs.skeleton_logits,
                                               mined.initial_skeleton, mined.valid)
            local_ce = balanced_local_ce(final, label, mined.discontinuity)
            total = (base.total + cfg.initial_weight * initial_ce + cfg.skeleton_weight * skeleton_loss
                     + cfg.discontinuity_weight * discontinuity_loss + cfg.consistency_weight * consistency
                     + cfg.local_refinement_weight * local_ce)
        count = int(mined.discontinuity.flatten(1).any(1).sum().item())
        return GLCPLossBreakdown(**vars(replace(base, total=total)), initial_ce=initial_ce,
                                 skeleton_loss=skeleton_loss, discontinuity_loss=discontinuity_loss,
                                 consistency_loss=consistency, local_ce=local_ce,
                                 discontinuity_sample_count=count, target_seconds=target_seconds)
