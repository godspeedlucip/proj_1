"""Original-grid case metrics and equal-source-group aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure, label
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .inference import Prediction


@dataclass(frozen=True)
class CaseMetrics:
    case_id: str
    group_id: str
    dice: float
    precision: float
    recall: float
    false_positive_mm3: float
    pred_components: int
    target_components: int
    skeleton_distance_mm: float | None
    empty_status: str
    iou: float
    mse: float
    mae: float
    skeleton_recall: float | None = None
    skeleton_precision: float | None = None
    hd95_mm: float | None = None
    skeleton_tolerance_mm: float | None = None
    missed_detection: bool = False


def _mm_points(mask, affine):
    return np.argwhere(mask)[:, ::-1] @ affine[:3, :3].T + affine[:3, 3]


def _nearest_distances(first, second):
    return cKDTree(second).query(first)[0], cKDTree(first).query(second)[0]


def compute_case_metrics(prediction: Prediction, target: np.ndarray, *, case_id: str,
                         group_id: str, skeleton_tolerance_mm: float | None = None) -> CaseMetrics:
    if skeleton_tolerance_mm is not None and (isinstance(skeleton_tolerance_mm, bool)
            or not np.isfinite(skeleton_tolerance_mm) or skeleton_tolerance_mm <= 0):
        raise ValueError("Skeleton tolerance must be a finite positive distance in mm")
    predicted, truth = prediction.mask, target
    probability = np.asarray(prediction.probability)
    if (predicted.shape != truth.shape or not np.isin(predicted, (0, 1)).all()
            or not np.isin(truth, (0, 1)).all() or probability.shape != truth.shape
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Metrics require aligned binary masks and finite foreground probabilities")
    squared_error = 0.0
    absolute_error = 0.0
    for start in range(0, truth.shape[0], 16):
        difference = probability[start:start + 16].astype(np.float32, copy=False) - truth[start:start + 16]
        squared_error += float(np.square(difference, dtype=np.float64).sum())
        absolute_error += float(np.abs(difference, dtype=np.float64).sum())
    mse = squared_error / truth.size
    mae = absolute_error / truth.size
    predicted, truth = predicted.astype(bool), truth.astype(bool)
    n_pred, n_target = int(predicted.sum()), int(truth.sum())
    overlap = int((predicted & truth).sum())
    union = n_pred + n_target - overlap
    iou = overlap / union if union else 1.0
    status, distance = "none", None
    sk_recall = sk_precision = hd95 = None
    tolerance = skeleton_tolerance_mm
    affine = prediction.meta.affine_mm
    if not n_pred and not n_target:
        dice = precision = recall = 1.
        distance, status = 0., "both_empty"
    elif not n_pred:
        dice = precision = recall = 0.
        status = "empty_prediction"
        sk_recall = 0.0 if tolerance is not None else None
    elif not n_target:
        dice = precision = 0.
        recall, status = 1., "empty_target"
        sk_precision = 0.0 if tolerance is not None else None
    else:
        dice = 2 * overlap / (n_pred + n_target)
        precision, recall = overlap / n_pred, overlap / n_target
        p_points, g_points = (_mm_points(skeletonize(mask, method="lee"), affine)
                              for mask in (predicted, truth))
        if len(p_points) and len(g_points):
            p_to_g, g_to_p = _nearest_distances(p_points, g_points)
            distance = float((p_to_g.mean() + g_to_p.mean()) / 2)
            if tolerance is not None:
                # Allow only floating point roundoff at an inclusive threshold.
                edge = tolerance + max(1., tolerance) * 1e-12
                sk_precision = float(np.mean(p_to_g <= edge))
                sk_recall = float(np.mean(g_to_p <= edge))
        else:
            status = "empty_skeleton"
            if tolerance is not None:
                sk_recall = 0. if len(g_points) else None
                sk_precision = 0. if len(p_points) else None
        neighbors = generate_binary_structure(3, 1)
        p_surface, g_surface = (_mm_points(mask & ~binary_erosion(mask, structure=neighbors), affine)
                                for mask in (predicted, truth))
        p_to_g, g_to_p = _nearest_distances(p_surface, g_surface)
        hd95 = float(max(np.percentile(p_to_g, 95), np.percentile(g_to_p, 95)))
    structure = np.ones((3, 3, 3), bool)
    return CaseMetrics(case_id, group_id, float(dice), float(precision), float(recall),
                       float((n_pred - overlap) * abs(np.linalg.det(prediction.meta.affine_mm[:3, :3]))),
                       int(label(predicted, structure)[1]), int(label(truth, structure)[1]),
                       distance, status, float(iou), float(mse), float(mae),
                       sk_recall, sk_precision, hd95, tolerance, bool(n_target and not n_pred))


def aggregate_group_metrics(rows) -> dict:
    rows = list(rows)
    if not rows or len({row.case_id for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate case metrics")
    tolerances = {row.skeleton_tolerance_mm for row in rows}
    if len(tolerances) != 1:
        raise ValueError("Group aggregation requires the same skeleton tolerance for all cases")
    tolerance = tolerances.pop()
    keys = ("dice", "iou", "mse", "mae", "precision", "recall",
            "false_positive_mm3", "pred_components", "target_components",
            "skeleton_distance_mm", "skeleton_recall", "skeleton_precision", "hd95_mm")
    groups = {}
    for group_id in sorted({row.group_id for row in rows}):
        members = [row for row in rows if row.group_id == group_id]
        values = {}
        for key in keys:
            valid = [getattr(row, key) for row in members if getattr(row, key) is not None]
            values[key] = float(np.mean(valid)) if valid else None
        values.update(case_count=len(members), skeleton_tolerance_mm=tolerance,
                      valid_case_denominators={key: sum(getattr(row, key) is not None for row in members)
                                               for key in keys},
                      missed_detections=sum(row.missed_detection for row in members),
                      hd95_failures=sum(row.hd95_mm is None for row in members),
                      distance_valid_cases=sum(row.skeleton_distance_mm is not None for row in members),
                      distance_failures=sum(row.skeleton_distance_mm is None for row in members))
        groups[group_id] = values
    mean, std, denominator = {}, {}, {}
    for key in keys:
        valid = [group[key] for group in groups.values() if group[key] is not None]
        mean[key] = float(np.mean(valid)) if valid else None
        std[key] = float(np.std(valid, ddof=0)) if valid else None
        denominator[key] = len(valid)
    return {"groups": groups, "mean": mean, "std": std, "skeleton_tolerance_mm": tolerance,
            "valid_case_denominators": {key: sum(getattr(row, key) is not None for row in rows)
                                        for key in keys},
            "missed_detections": sum(row.missed_detection for row in rows),
            "hd95_failures": sum(row.hd95_mm is None for row in rows),
            "hd95_failure_cases": [row.case_id for row in rows if row.hd95_mm is None],
            "valid_group_denominators": denominator, "case_count": len(rows),
            "group_count": len(groups), "std_ddof": 0,
            "distance_valid_cases": sum(row.skeleton_distance_mm is not None for row in rows),
            "distance_failures": sum(row.skeleton_distance_mm is None for row in rows),
            "distance_failure_cases": [row.case_id for row in rows if row.skeleton_distance_mm is None]}
