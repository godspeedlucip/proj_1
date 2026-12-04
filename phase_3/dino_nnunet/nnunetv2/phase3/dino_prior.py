"""Frozen 3DINO teacher and trainable, pinned ViT-Adapter spatial prior."""

from functools import partial
from types import FunctionType, MethodType

from torch import Tensor, nn

from .initialization import named_rng
from .runtime import load_3dino_modules


def sample_hdw(sampler, values, shapes, locations, weights):
    """Project the upstream (H,D,W) locations into grid_sample's (W,H,D)."""
    return sampler(values, shapes, locations[..., [2, 0, 1]], weights)


def _construct_vit():
    vit, _, _ = load_3dino_modules()
    # Teacher settings from train/vit3d_highres + ssl3d_default_config.
    return vit.vit_large_3d(img_size=112, patch_size=16, in_chans=1, init_values=1e-5,
                            block_chunks=4, ffn_layer="mlp",
                            qkv_bias=True, proj_bias=True, ffn_bias=True)


def _construct_adapter(vit):
    _, adapter_module, attention = load_3dino_modules()
    adapter = adapter_module.ViTAdapter(vit, input_channels=1)
    # Bind an instance-local forward with the single sampling-boundary change.
    # The pinned upstream source and the global PyTorch API remain unmodified.
    source = attention.MSDeformAttn.forward
    scope = dict(source.__globals__,
                 ms_deform_attn_core_pytorch=partial(sample_hdw, attention.ms_deform_attn_core_pytorch))
    corrected = FunctionType(source.__code__, scope, source.__name__,
                             source.__defaults__, source.__closure__)
    corrected.__kwdefaults__ = source.__kwdefaults__
    modules = [m for m in adapter.modules() if isinstance(m, attention.MSDeformAttn)]
    if "ms_deform_attn_core_pytorch" not in source.__code__.co_names or len(modules) != 10:
        raise RuntimeError("Unexpected 3DINO deformable-attention layout for the pinned revision")
    for module in modules:
        module.forward = MethodType(corrected, module)
    return adapter


class DinoPriorEncoder(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        with named_rng(seed, "prior.3dino.vit"):
            vit = _construct_vit()
        with named_rng(seed, "prior.3dino.adapter"):
            self.adapter = _construct_adapter(vit)
        self.vit_model.requires_grad_(False).eval()

    @property
    def vit_model(self) -> nn.Module:
        return self.adapter.vit_model

    def train(self, mode: bool = True):
        super().train(mode)
        self.vit_model.eval()
        return self

    def forward(self, view: Tensor) -> dict[int, Tensor]:
        if view.ndim != 5 or view.shape[1] != 1 or any(n < 32 or n % 32 for n in view.shape[2:]):
            raise ValueError("3DINO requires [B,1,D,H,W] with spatial axes divisible by 32")
        f2 = self.adapter(view)[1]
        expected = (view.shape[0], 1024, *(n // 4 for n in view.shape[2:]))
        if tuple(f2.shape) != expected:
            raise ValueError(f"3DINO stride-4 grid mismatch: f2={tuple(f2.shape)}, expected={expected}")
        return {4: f2}
