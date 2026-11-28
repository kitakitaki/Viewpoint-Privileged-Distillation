"""Paste a frozen ROI shape refiner into original-size frames and score it."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from train_shape_refiner import BATCH, ShapeRefiner, VehicleShapeDataset
from train_shape_refiner_v2 import BATCH as V2_BATCH, GlobalShapeNet
from vehicle_metrics import vehicle_scores


ROOT = Path("data/vkitti2_selected")
DEPTH_CACHE = Path("data/depth_baseline_predictions")
FRAMES = Path("data/manifests/frames.csv")


def crop_box(row: dict) -> tuple[int, int, int, int]:
    width = int(row["right"]) - int(row["left"]) + 1
    height = int(row["bottom"]) - int(row["top"]) + 1
    side = 1.25 * max(width, height)
    center_x = (int(row["left"]) + int(row["right"])) / 2
    center_y = (int(row["top"]) + int(row["bottom"])) / 2
    return tuple(round(value) for value in (
        center_x - side / 2, center_y - side / 2,
        center_x + side / 2, center_y + side / 2,
    ))


def paste_correction(depth: np.ndarray, correction: np.ndarray, row: dict,
                     mask: np.ndarray, valid: np.ndarray, offset: float = 0.0,
                     replace_shape: bool = False) -> None:
    left, top, right, bottom = crop_box(row)
    enlarged = np.asarray(Image.fromarray(correction).resize(
        (right - left, bottom - top), Image.Resampling.BILINEAR))
    x0, x1 = max(left, 0), min(right, depth.shape[1])
    y0, y1 = max(top, 0), min(bottom, depth.shape[0])
    patch = enlarged[y0 - top:y1 - top, x0 - left:x1 - left]
    inside = (mask[y0:y1, x0:x1] == int(row["track_id"]) + 1) & valid[y0:y1, x0:x1]
    centered = patch[inside] - patch[inside].mean()
    region = depth[y0:y1, x0:x1]
    if replace_shape:
        mean_depth = region[inside].mean()
        region[inside] = mean_depth + centered + offset
    else:
        region[inside] += centered + offset


def main() -> None:
    mode, split = sys.argv[1:3]
    use_offset = "--offset" in sys.argv[3:]
    version = 2 if "--v2" in sys.argv[3:] else 1
    seed = int(next((arg for arg in sys.argv[3:] if arg not in ("--v2", "--offset")), 42))
    dataset = VehicleShapeDataset(split, mode)
    loader = DataLoader(dataset, batch_size=V2_BATCH if version == 2 else BATCH, num_workers=0)
    suffix = f"_seed{seed}" if seed != 42 else ""
    run = Path(f"runs/shape_refiner_v2_{mode}{suffix}" if version == 2 else f"runs/shape_refiner_{mode}{suffix}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (GlobalShapeNet() if version == 2 else ShapeRefiner()).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
    model.eval()
    corrections = []
    with torch.no_grad():
        for inputs, _, valid, _ in loader:
            inputs, mask = inputs.to(device), valid.to(device).float()
            prediction = model(inputs, mask)
            if version == 2:
                coarse = inputs[:, 3] * 80
                coarse_shape = (coarse - (coarse * mask).sum((1, 2))[:, None, None] / mask.sum((1, 2))[:, None, None]) * mask
                prediction = prediction + coarse_shape
            corrections.extend(prediction.cpu().numpy())

    vehicles_by_frame = defaultdict(list)
    for row, correction in zip(dataset.rows, corrections):
        vehicles_by_frame[(row["scene"], row["frame"])].append((row, correction))
    with FRAMES.open(newline="", encoding="utf-8") as source:
        frames = [row for row in csv.DictReader(source) if row["split"] == split]
    offsets = {}
    if use_offset:
        with (Path("runs/mean_offset_v1") / f"predictions_{split}.csv").open(newline="", encoding="utf-8") as source:
            offsets = {(row["scene"], row["frame"], row["track_id"]): float(row["predicted_offset_m"])
                       for row in csv.DictReader(source)}
    baseline_rows, refined_rows = [], []
    pixel_count = baseline_absrel = refined_absrel = baseline_squared = refined_squared = 0.0
    for index, frame in enumerate(frames):
        scene, number = frame["scene"], frame["frame"]
        with Image.open(ROOT / frame["depth_path"]) as source:
            truth = np.asarray(source, dtype=np.float32) / 100
        with Image.open(ROOT / frame["mask_path"]) as source:
            mask = np.asarray(source)
        small = np.load(DEPTH_CACHE / scene / f"depth_{int(number):05d}.npy")
        baseline = F.interpolate(torch.from_numpy(small)[None, None], size=truth.shape,
                                 mode="bilinear", align_corners=False)[0, 0].numpy()
        refined = baseline.copy()
        valid = (truth > 0.1) & (truth <= 80)
        for row, correction in vehicles_by_frame[(scene, number)]:
            offset = offsets[(scene, number, row["track_id"])] if use_offset else 0.0
            paste_correction(refined, correction, row, mask, valid, offset, replace_shape=version == 2)
        for prediction, output, prefix in ((baseline, baseline_rows, "baseline"),
                                           (refined, refined_rows, "refined")):
            error = prediction[valid] - truth[valid]
            if prefix == "baseline":
                baseline_absrel += (np.abs(error) / truth[valid]).sum()
                baseline_squared += np.square(error).sum()
            else:
                refined_absrel += (np.abs(error) / truth[valid]).sum()
                refined_squared += np.square(error).sum()
            for score in vehicle_scores(prediction, truth, mask):
                output.append({"scene": scene, "frame": number, **score})
        pixel_count += valid.sum()
        if (index + 1) % 200 == 0:
            print(f"{mode} {split}: {index + 1}/{len(frames)} frames", flush=True)
    keys = [(row["scene"], row["frame"], row["track_id"]) for row in baseline_rows]
    assert keys == [(row["scene"], row["frame"], row["track_id"]) for row in refined_rows]
    summary = {
        "mode": mode, "version": version, "split": split, "with_mean_offset": use_offset, "frames": len(frames),
        "vehicle_observations": len(keys),
        "baseline_shape_mae_m": float(np.mean([row["shape_mae_m"] for row in baseline_rows])),
        "refined_shape_mae_m": float(np.mean([row["shape_mae_m"] for row in refined_rows])),
        "baseline_gradient_mae_m": float(np.mean([row["gradient_mae_m"] for row in baseline_rows])),
        "refined_gradient_mae_m": float(np.mean([row["gradient_mae_m"] for row in refined_rows])),
        "baseline_difference8_mae_m": float(np.mean([row["difference8_mae_m"] for row in baseline_rows])),
        "refined_difference8_mae_m": float(np.mean([row["difference8_mae_m"] for row in refined_rows])),
        "baseline_mean_abs_error_m": float(np.mean([abs(row["mean_error_m"]) for row in baseline_rows])),
        "refined_mean_abs_error_m": float(np.mean([abs(row["mean_error_m"]) for row in refined_rows])),
        "baseline_absrel": float(baseline_absrel / pixel_count),
        "refined_absrel": float(refined_absrel / pixel_count),
        "baseline_rmse_m": float(np.sqrt(baseline_squared / pixel_count)),
        "refined_rmse_m": float(np.sqrt(refined_squared / pixel_count)),
    }
    suffix = "_with_offset" if use_offset else ""
    (run / f"fused_{split}{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (run / f"fused_vehicle_scores_{split}{suffix}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["scene", "frame", "track_id", "baseline_shape_mae_m", "refined_shape_mae_m"])
        writer.writeheader()
        for base, update in zip(baseline_rows, refined_rows):
            writer.writerow({"scene": base["scene"], "frame": base["frame"], "track_id": base["track_id"],
                             "baseline_shape_mae_m": base["shape_mae_m"], "refined_shape_mae_m": update["shape_mae_m"]})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
