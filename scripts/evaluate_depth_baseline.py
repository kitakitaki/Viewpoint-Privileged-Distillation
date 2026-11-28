"""Evaluate a frozen depth checkpoint on one VKITTI 2 scene split.

Test once after selecting the checkpoint with the validation scene:
    python scripts/evaluate_depth_baseline.py test
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from train_depth_baseline import DepthNet, FrameDataset
from vehicle_metrics import vehicle_scores


ROOT = Path("data/vkitti2_selected")
FRAMES = Path("data/manifests/frames.csv")
VEHICLES = Path("data/manifests/vehicles.csv")
RUN = Path("runs/depth_baseline_v1")


def main() -> None:
    split = sys.argv[1]
    with FRAMES.open(newline="", encoding="utf-8") as source:
        frames = [row for row in csv.DictReader(source) if row["split"] == split]
    with VEHICLES.open(newline="", encoding="utf-8") as source:
        labels = {
            (row["scene"], row["frame"], int(row["track_id"])): row
            for row in csv.DictReader(source) if row["split"] == split
        }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthNet().to(device)
    checkpoint = torch.load(RUN / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = FrameDataset(split)
    pixel_count = absrel_sum = squared_sum = 0.0
    vehicle_rows = []
    for index, row in enumerate(frames):
        image, _ = dataset[index]
        with torch.no_grad():
            prediction = model(image[None].to(device))
        with Image.open(ROOT / row["depth_path"]) as source:
            reference = np.asarray(source, dtype=np.float32) / 100.0
        prediction = F.interpolate(prediction, size=reference.shape, mode="bilinear", align_corners=False)
        prediction = prediction[0, 0].cpu().numpy()
        with Image.open(ROOT / row["mask_path"]) as source:
            mask = np.asarray(source)
        valid = (reference > 0.1) & (reference <= 80)
        error = prediction[valid] - reference[valid]
        pixel_count += valid.sum()
        absrel_sum += (np.abs(error) / reference[valid]).sum()
        squared_sum += np.square(error).sum()
        for score in vehicle_scores(prediction, reference, mask):
            key = (row["scene"], row["frame"], score["track_id"])
            label = labels[key]
            vehicle_rows.append({
                "scene": row["scene"],
                "frame": int(row["frame"]),
                "class": label["class"],
                "alpha_rad": float(label["alpha_rad"]),
                **score,
            })
        if (index + 1) % 100 == 0:
            print(f"{split}: {index + 1}/{len(frames)} frames", flush=True)

    summary = {
        "split": split,
        "checkpoint_epoch": checkpoint["epoch"],
        "frames": len(frames),
        "valid_pixels": int(pixel_count),
        "vehicle_observations": len(vehicle_rows),
        "absrel": float(absrel_sum / pixel_count),
        "rmse_m": float(np.sqrt(squared_sum / pixel_count)),
        "vehicle_shape_mae_m": float(np.mean([row["shape_mae_m"] for row in vehicle_rows])),
        "vehicle_absolute_mae_m": float(np.mean([row["absolute_mae_m"] for row in vehicle_rows])),
        "vehicle_mean_abs_error_m": float(np.mean([abs(row["mean_error_m"]) for row in vehicle_rows])),
    }
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / f"eval_{split}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (RUN / f"vehicle_scores_{split}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(vehicle_rows[0]))
        writer.writeheader()
        writer.writerows(vehicle_rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
