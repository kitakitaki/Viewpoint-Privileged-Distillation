"""Evaluate a frozen B/C/D vehicle refiner on the same cached instance ROIs."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_shape_refiner import BATCH, ShapeRefiner, VehicleShapeDataset
from train_shape_refiner_v2 import BATCH as V2_BATCH, GlobalShapeNet


def main() -> None:
    mode, split = sys.argv[1:3]
    version = "--v2" in sys.argv[3:]
    seed = int(next((arg for arg in sys.argv[3:] if arg != "--v2"), 42))
    dataset = VehicleShapeDataset(split, mode)
    loader = DataLoader(dataset, batch_size=V2_BATCH if version else BATCH, num_workers=0)
    suffix = f"_seed{seed}" if seed != 42 else ""
    run = Path(f"runs/shape_refiner_v2_{mode}{suffix}" if version else f"runs/shape_refiner_{mode}{suffix}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (GlobalShapeNet() if version else ShapeRefiner()).to(device)
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = []
    with torch.no_grad():
        for inputs, target, valid, _ in loader:
            inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
            correction = model(inputs, valid.float())
            pixels = valid.sum((1, 2))
            baseline = (target.abs() * valid).sum((1, 2)) / pixels
            refined = ((correction - target).abs() * valid).sum((1, 2)) / pixels
            for baseline_mae, refined_mae in zip(baseline.tolist(), refined.tolist()):
                label = dataset.rows[len(rows)]
                rows.append({
                    "scene": label["scene"],
                    "frame": label["frame"],
                    "track_id": label["track_id"],
                    "class": label["class"],
                    "alpha_rad": label["alpha_rad"],
                    "baseline_shape_mae_m": baseline_mae,
                    "refined_shape_mae_m": refined_mae,
                })
    summary = {
        "mode": mode,
        "version": 2 if version else 1,
        "split": split,
        "checkpoint_epoch": checkpoint["epoch"],
        "vehicle_observations": len(rows),
        "baseline_shape_mae_m": float(np.mean([row["baseline_shape_mae_m"] for row in rows])),
        "refined_shape_mae_m": float(np.mean([row["refined_shape_mae_m"] for row in rows])),
    }
    (run / f"eval_{split}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (run / f"vehicle_scores_{split}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
