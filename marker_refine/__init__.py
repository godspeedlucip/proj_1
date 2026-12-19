"""Marker-conditioned residual nnU-Net for local stent refinement."""

from .cohort import plan

__all__ = [
    "ResidualUNet", "plan", "marker_features", "image_features", "losses", "adaptive_forward",
]


def __getattr__(name):
    # The CLI selects the physical GPU before torch is imported.
    if name == "adaptive_forward":
        from .adaptive import adaptive_forward
        return adaptive_forward
    if name in __all__:
        from . import network
        return getattr(network, name)
    raise AttributeError(name)
