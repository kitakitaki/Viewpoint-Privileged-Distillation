"""Check whether a refiner merely flattens every visible vehicle surface."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("data/vkitti2_selected")
FRAMES = Path("data/manifests/frames.csv")
VEHICLES = Path("data/manifests/vehicles.csv")
RUN = Path("runs/flat_vehicle_baseline")


def main() -> None:
    split = sys.argv[1]
    with FRAMES.open(newline="", encoding="utf-8") as source:
        frames = {(row["scene"], row["frame"]): row for row in csv.DictReader(source) if row["split"] == split}
    with VEHICLES.open(newline="", encoding="utf-8") as source:
        vehicles = [row for row in csv.DictReader(source) if row["split"] == split]
    current_key = None
    scores = []
    for row in vehicles:
        key = (row["scene"], row["frame"])
        if key != current_key:
            frame = frames[key]
            with Image.open(ROOT / frame["depth_path"]) as source:
                truth = np.asarray(source, dtype=np.float32) / 100
            with Image.open(ROOT / frame["mask_path"]) as source:
                mask = np.asarray(source)
            current_key = key
        inside = (mask == int(row["track_id"]) + 1) & (truth > 0.1) & (truth <= 80)
        values = truth[inside]
        horizontal = inside[:, 1:] & inside[:, :-1]
        vertical = inside[1:, :] & inside[:-1, :]
        gradients = np.concatenate((np.abs(truth[:, 1:] - truth[:, :-1])[horizontal],
                                    np.abs(truth[1:, :] - truth[:-1, :])[vertical]))
        horizontal8 = inside[:, 8:] & inside[:, :-8]
        vertical8 = inside[8:, :] & inside[:-8, :]
        differences8 = np.concatenate((np.abs(truth[:, 8:] - truth[:, :-8])[horizontal8],
                                       np.abs(truth[8:, :] - truth[:-8, :])[vertical8]))
        scores.append({
            "scene": row["scene"], "frame": row["frame"], "track_id": row["track_id"],
            "flat_shape_mae_m": float(np.abs(values - values.mean()).mean()),
            "flat_gradient_mae_m": float(gradients.mean()),
            "flat_difference8_mae_m": float(differences8.mean()),
            "mean_depth_m": float(values.mean()),
            "valid_pixels": int(inside.sum()),
        })
    RUN.mkdir(parents=True, exist_ok=True)
    summary = {"split": split, "observations": len(scores),
               "flat_shape_mae_m": float(np.mean([row["flat_shape_mae_m"] for row in scores])),
               "flat_gradient_mae_m": float(np.mean([row["flat_gradient_mae_m"] for row in scores])),
               "flat_difference8_mae_m": float(np.mean([row["flat_difference8_mae_m"] for row in scores]))}
    (RUN / f"summary_{split}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (RUN / f"vehicle_scores_{split}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
