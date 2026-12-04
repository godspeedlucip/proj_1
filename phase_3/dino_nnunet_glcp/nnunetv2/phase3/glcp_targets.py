"""Deterministic GLCP supervision on the augmented patch's physical grid."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch
from torch import Tensor


@dataclass
class GLCPTargets:
    skeleton: Tensor
    discontinuity: Tensor
    initial_skeleton: Tensor
    valid: Tensor


NEIGHBORS = np.ones((3, 3, 3), dtype=np.uint8)
NEIGHBORS[1, 1, 1] = 0


def _skeleton(mask: np.ndarray) -> np.ndarray:
    if mask.any():
        return skeletonize(mask, method="lee") != 0
    return mask


def _interior_endpoints(skeleton: np.ndarray, valid: np.ndarray, spacing: np.ndarray,
                        margin: float) -> np.ndarray:
    counts = ndimage.convolve(skeleton.astype(np.uint8), NEIGHBORS, mode="constant")
    points = np.argwhere(skeleton & (counts <= 1))
    if not len(points):
        return points
    from_edge = np.minimum(points + 1, np.asarray(valid.shape) - points) * spacing
    points = points[(from_edge > margin).all(axis=1)]
    if len(points) and not valid.all():
        distances = ndimage.distance_transform_edt(valid, sampling=spacing)
        points = points[distances[tuple(points.T)] > margin]
    return points


def _unmatched(source: np.ndarray, other: np.ndarray, spacing: np.ndarray, match: float) -> np.ndarray:
    _, nearest = cKDTree(other * spacing).query(source * spacing)
    # Subtract grid indices before scaling so symmetric distances stay equal.
    distances = np.linalg.norm((source - other[nearest]) * spacing, axis=1)
    return source[(distances > match) & (distances >= distances.mean() + distances.std(ddof=0))]


def _cluster_representatives(points: np.ndarray, spacing: np.ndarray, radius: float) -> np.ndarray:
    points = np.unique(points, axis=0)
    if len(points) < 2:
        return points
    pairs = cKDTree(points * spacing).query_pairs(radius, output_type="ndarray")
    graph = sparse.coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                              shape=(len(points), len(points))).tocsr()
    _, clusters = sparse.csgraph.connected_components(graph, directed=False)
    _, first_idx = np.unique(clusters, return_index=True)
    return points[first_idx]


@torch.no_grad()
def build_glcp_targets(initial_logits: Tensor, target: Tensor, spacing_mm: tuple[float, float, float], *,
                       endpoint_match_mm: float, endpoint_margin_mm: float,
                       cluster_radius_mm: float, window_side_mm: float) -> GLCPTargets:
    spacing = np.asarray(spacing_mm, dtype=float)
    size = np.maximum(1, np.floor(window_side_mm / spacing + 0.5).astype(int))
    valid = target != 2
    truth = (target == 1).cpu().numpy()
    # For two classes this is argmax == 1, with ties assigned to background.
    initial = ((initial_logits[:, 1:2] > initial_logits[:, :1]) & valid).cpu().numpy()
    valid_cpu = valid.cpu().numpy()
    discontinuity = np.zeros_like(truth)
    shape = np.asarray(target.shape[2:])
    for mask, pred, valid_patch, windows in zip(truth[:, 0], initial[:, 0],
                                               valid_cpu[:, 0], discontinuity[:, 0]):
        mask[:] = _skeleton(mask)
        pred[:] = _skeleton(pred)
        if not mask.any():
            continue
        target_points = _interior_endpoints(mask, valid_patch, spacing, endpoint_margin_mm)
        pred_points = _interior_endpoints(pred, valid_patch, spacing, endpoint_margin_mm)
        if len(target_points) and len(pred_points):
            candidates = np.concatenate((
                _unmatched(pred_points, target_points, spacing, endpoint_match_mm),
                _unmatched(target_points, pred_points, spacing, endpoint_match_mm),
            ))
        else:
            candidates = np.concatenate((target_points, pred_points))
        for point in _cluster_representatives(candidates, spacing, cluster_radius_mm):
            start = point - size // 2
            lower = np.maximum(0, start)
            upper = np.minimum(shape, start + size)
            windows[tuple(slice(lo, hi) for lo, hi in zip(lower, upper))] = True
        windows &= valid_patch
    return GLCPTargets(
        torch.from_numpy(truth).to(target.device),
        torch.from_numpy(discontinuity).to(target.device),
        torch.from_numpy(initial).to(target.device),
        valid,
    )
