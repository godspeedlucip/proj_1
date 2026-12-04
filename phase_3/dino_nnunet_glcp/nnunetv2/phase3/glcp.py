"""Full-resolution auxiliary heads and 3D discontinuity-aware refinement."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class GLCPTrainingOutput:
    segmentation: Tensor | list[Tensor]
    initial_logits: Tensor
    skeleton_logits: Tensor
    discontinuity_logits: Tensor


class GLCPRefinement(nn.Module):
    def __init__(self, in_channels: int, refine_channels: int):
        super().__init__()
        self.skeleton_head = nn.Conv3d(in_channels, 2, 1)
        self.discontinuity_head = nn.Conv3d(in_channels, 2, 1)
        self.context_projection = nn.Conv3d(in_channels, refine_channels, 1)
        channels = refine_channels + 2
        self.spatial_context = nn.Conv3d(channels, channels, 3, padding=1, groups=channels)
        self.activation = nn.LeakyReLU(negative_slope=0.01)
        self.residual_head = nn.Conv3d(channels, 2, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, features: Tensor, initial_logits: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        skeleton = self.skeleton_head(features)
        discontinuity = self.discontinuity_head(features)
        attention = 1 + skeleton.softmax(dim=1)[:, 1:2] + discontinuity.softmax(dim=1)[:, 1:2]
        context = torch.cat((self.context_projection(features), initial_logits), dim=1)
        context = self.activation(self.spatial_context(context))
        final = initial_logits + self.residual_head(context * attention)
        return final, skeleton, discontinuity
