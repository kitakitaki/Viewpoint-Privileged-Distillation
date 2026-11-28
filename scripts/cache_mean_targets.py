"""Measure each vehicle's metric mean-depth residual from the frozen D0 map."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


ROOT = Path("data/vkitti2_selected")
DEPTH_CACHE = Path("data/depth_baseline_predictions")
FRAMES = Path("data/manifests/frames.csv")
VEHICLES = Path("data/manifests/vehicles.csv")
OUTPUT = Path("data/manifests/vehicle_mean_targets.csv")


def main() -> None:
    with FRAMES.open(newline="", encoding="utf-8") as source:
        frames = list(csv.DictReader(source))
    by_frame = defaultdict(list)
    with VEHICLES.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            by_frame[(row["scene"], row["frame"])].append(row)
    results = []
    for index, frame in enumerate(frames):
        scene, number = frame["scene"], frame["frame"]
        labels = by_frame[(scene, number)]
        if not labels:
            continue
        with Image.open(ROOT / frame["depth_path"]) as source:
            truth = np.asarray(source, dtype=np.float32) / 100
        with Image.open(ROOT / frame["mask_path"]) as source:
            mask = np.asarray(source)
        small = np.load(DEPTH_CACHE / scene / f"depth_{int(number):05d}.npy")
        coarse = F.interpolate(torch.from_numpy(small)[None, None], size=truth.shape,
                               mode="bilinear", align_corners=False)[0, 0].numpy()
        valid = (truth > 0.1) & (truth <= 80)
        for row in labels:
            inside = (mask == int(row["track_id"]) + 1) & valid
            results.append({
                "split": row["split"], "scene": scene, "frame": number,
                "track_id": row["track_id"], "mean_target_m": float((truth[inside] - coarse[inside]).mean()),
            })
        if (index + 1) % 500 == 0:
            print(f"{index + 1}/{len(frames)} frames", flush=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {split: {"observations": len(values),
                       "mean_abs_target_m": float(np.mean(np.abs(values)))}
               for split in ("train", "val", "test")
               for values in [[row["mean_target_m"] for row in results if row["split"] == split]]}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
