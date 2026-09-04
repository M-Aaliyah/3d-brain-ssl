#!/usr/bin/env python
"""
CARE-Whole Heart Dice and HD95 metrics.

The downstream CARE preprocessing remaps labels to:
0 background
1 LV myocardium
2 left atrium
3 left ventricle
4 right atrium
5 right ventricle
6 ascending aorta
7 pulmonary artery

Metrics are computed independently for each foreground structure.

Empty-mask convention:
GT empty, prediction empty then Dice=1, HD95=0
exactly one mask empty then Dice=0, HD95=physical image diagonal (mm)

The finite HD95 penalty prevents failed/empty predictions from disappearing
from the aggregate HD95.
"""

from collections import OrderedDict

import numpy as np
import surface_distance

CARE_LABELS = OrderedDict(
    [
        ("MYO", 1),
        ("LA", 2),
        ("LV", 3),
        ("RA", 4),
        ("RV", 5),
        ("AO", 6),
        ("PA", 7),
    ]
)

CARE_LABEL_NAMES = {
    "MYO": "LV myocardium",
    "LA": "left atrium",
    "LV": "left ventricle",
    "RA": "right atrium",
    "RV": "right ventricle",
    "AO": "ascending aorta",
    "PA": "pulmonary artery",
}


def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Binary Dice coefficient."""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    gt_mask = np.asarray(gt_mask, dtype=bool)

    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Shape mismatch: prediction {pred_mask.shape}, GT {gt_mask.shape}"
        )

    pred_n = int(pred_mask.sum())
    gt_n = int(gt_mask.sum())

    if pred_n == 0 and gt_n == 0:
        return 1.0
    if pred_n == 0 or gt_n == 0:
        return 0.0

    intersection = np.logical_and(pred_mask, gt_mask).sum()
    return float(2.0 * intersection / (pred_n + gt_n))


def physical_diagonal_mm(shape, spacing) -> float:
    """
    Maximum centre-to-centre distance across the evaluated voxel grid.
    """
    shape = np.asarray(shape, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    extent = np.maximum(shape - 1.0, 0.0) * spacing
    return float(np.linalg.norm(extent))


def hd95_score(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing,
) -> tuple[float, bool]:
    """
    Symmetric robust Hausdorff distance at the 95th percentile, in mm.

    Returns:
        hd95, used_empty_penalty
    """
    pred_mask = np.asarray(pred_mask, dtype=bool)
    gt_mask = np.asarray(gt_mask, dtype=bool)

    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"Shape mismatch: prediction {pred_mask.shape}, GT {gt_mask.shape}"
        )

    pred_empty = not pred_mask.any()
    gt_empty = not gt_mask.any()

    if pred_empty and gt_empty:
        return 0.0, False

    if pred_empty or gt_empty:
        return physical_diagonal_mm(gt_mask.shape, spacing), True

    surface_distances = surface_distance.compute_surface_distances(
        gt_mask,
        pred_mask,
        tuple(float(x) for x in spacing),
    )
    hd95 = surface_distance.compute_robust_hausdorff(surface_distances, 95)
    return float(hd95), False


def evaluate_case(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    spacing=(1.0, 1.0, 1.0),
):
    """Return one metric row per CARE foreground structure."""
    prediction = np.rint(prediction).astype(np.int16)
    ground_truth = np.rint(ground_truth).astype(np.int16)

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: prediction {prediction.shape}, "
            f"GT {ground_truth.shape}"
        )

    pred_values = set(np.unique(prediction).tolist())
    gt_values = set(np.unique(ground_truth).tolist())
    valid_values = set(range(8))

    if not pred_values.issubset(valid_values):
        raise ValueError(f"Prediction contains invalid labels: {sorted(pred_values)}")
    if not gt_values.issubset(valid_values):
        raise ValueError(f"GT contains invalid labels: {sorted(gt_values)}")

    rows = []
    for short_name, label_value in CARE_LABELS.items():
        if label_value == 0:
            continue
        pred_mask = prediction == label_value
        gt_mask = ground_truth == label_value

        dice = dice_score(pred_mask, gt_mask)
        hd95, used_penalty = hd95_score(pred_mask, gt_mask, spacing)

        rows.append(
            {
                "Label": short_name,
                "Structure": CARE_LABEL_NAMES[short_name],
                "LabelValue": label_value,
                "Dice": dice,
                "HD95": hd95,
                "GT_Voxels": int(gt_mask.sum()),
                "Pred_Voxels": int(pred_mask.sum()),
                "Empty_GT": bool(not gt_mask.any()),
                "Empty_Pred": bool(not pred_mask.any()),
                "HD95_EmptyPenalty": bool(used_penalty),
            }
        )

    return rows
