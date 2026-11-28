"""Per-vehicle depth metrics on visible instance masks.

Pass predictions and reference depths in metres at the same resolution.
Mask values follow VKITTI 2: track ID + 1, with zero for background.
"""

from __future__ import annotations

import numpy as np


def depth_difference_mae(prediction: np.ndarray, reference: np.ndarray,
                         mask: np.ndarray, offset: int) -> float:
    horizontal = mask[:, offset:] & mask[:, :-offset]
    vertical = mask[offset:, :] & mask[:-offset, :]
    errors = []
    if horizontal.any():
        errors.append(np.abs(
            (prediction[:, offset:] - prediction[:, :-offset])[horizontal]
            - (reference[:, offset:] - reference[:, :-offset])[horizontal]
        ))
    if vertical.any():
        errors.append(np.abs(
            (prediction[offset:, :] - prediction[:-offset, :])[vertical]
            - (reference[offset:, :] - reference[:-offset, :])[vertical]
        ))
    return float(np.concatenate(errors).mean()) if errors else float("nan")


def vehicle_scores(
    prediction: np.ndarray,
    reference: np.ndarray,
    instance_mask: np.ndarray,
    min_pixels: int = 1000,
    max_depth: float = 80.0,
) -> list[dict[str, float]]:
    valid = np.isfinite(prediction) & np.isfinite(reference) & (reference > 0.1) & (reference <= max_depth)
    scores = []
    for mask_value in np.unique(instance_mask):
        if mask_value == 0:
            continue
        mask = (instance_mask == mask_value) & valid
        count = int(mask.sum())
        if count < min_pixels:
            continue
        pred = prediction[mask].astype(np.float64)
        truth = reference[mask].astype(np.float64)
        shape_mae = np.abs((pred - pred.mean()) - (truth - truth.mean())).mean()
        mean_error = pred.mean() - truth.mean()
        absolute_mae = np.abs(pred - truth).mean()

        gradient_mae = depth_difference_mae(prediction, reference, mask, 1)
        difference8_mae = depth_difference_mae(prediction, reference, mask, 8)
        scores.append({
            "track_id": int(mask_value) - 1,
            "valid_pixels": count,
            "shape_mae_m": float(shape_mae),
            "mean_error_m": float(mean_error),
            "absolute_mae_m": float(absolute_mae),
            "gradient_mae_m": gradient_mae,
            "difference8_mae_m": difference8_mae,
        })
    return scores
