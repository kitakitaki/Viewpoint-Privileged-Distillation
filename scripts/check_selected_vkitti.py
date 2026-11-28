"""Check 20 aligned RGB/depth/mask frames before training."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("data/vkitti2_selected")
MANIFEST = Path("data/manifests")


def main() -> None:
    with (MANIFEST / "frames.csv").open(newline="", encoding="utf-8") as source:
        frames = list(csv.DictReader(source))
    with (MANIFEST / "vehicles.csv").open(newline="", encoding="utf-8") as source:
        vehicles = list(csv.DictReader(source))
    by_frame = {}
    for vehicle in vehicles:
        by_frame.setdefault((vehicle["scene"], vehicle["frame"]), []).append(vehicle)

    sampled = [frames[i] for i in np.linspace(0, len(frames) - 1, 20, dtype=int)]
    checked_vehicles = 0
    valid_fraction = []
    for row in sampled:
        with Image.open(ROOT / row["rgb_path"]) as image:
            rgb = np.asarray(image.convert("RGB"))
        with Image.open(ROOT / row["depth_path"]) as image:
            depth = np.asarray(image)
        with Image.open(ROOT / row["mask_path"]) as image:
            mask = np.asarray(image)
        if rgb.shape[:2] != depth.shape or depth.shape != mask.shape:
            raise ValueError(f"Shape mismatch: {row['scene']}/{row['frame']}")
        valid_fraction.append(float(((depth > 0) & (depth <= 8000)).mean()))
        for vehicle in by_frame.get((row["scene"], row["frame"]), []):
            pixels = int((mask == int(vehicle["track_id"]) + 1).sum())
            if pixels != int(vehicle["visible_pixels"]):
                raise ValueError(f"Mask pixel mismatch: {row['scene']}/{row['frame']}/{vehicle['track_id']}")
            checked_vehicles += 1
    result = {
        "sampled_frames": len(sampled),
        "checked_vehicle_masks": checked_vehicles,
        "mean_valid_depth_fraction_to_80m": float(np.mean(valid_fraction)),
        "rgb_depth_mask_shape": list(rgb.shape[:2]),
    }
    (MANIFEST / "sample_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
