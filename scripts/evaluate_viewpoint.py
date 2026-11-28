"""Evaluate the frozen vehicle-angle head on a fixed scene split."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_viewpoint import BATCH, RUN, VehicleDataset, ViewpointNet
from train_viewpoint_v2 import BATCH as V2_BATCH, RUN as V2_RUN, MaskedVehicleDataset, ViewpointNetV2


def main() -> None:
    split = sys.argv[1]
    version = "--v2" in sys.argv[2:]
    dataset = MaskedVehicleDataset(split) if version else VehicleDataset(split)
    loader = DataLoader(dataset, batch_size=V2_BATCH if version else BATCH, num_workers=0)
    run = V2_RUN if version else RUN
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (ViewpointNetV2() if version else ViewpointNet()).to(device)
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    estimates = []
    with torch.no_grad():
        for image, _ in loader:
            estimates.extend(model(image.to(device)).cpu().numpy())
    rows = []
    for label, vector in zip(dataset.rows, estimates):
        alpha = float(label["alpha_rad"])
        estimated = math.atan2(float(vector[1]), float(vector[0]))
        error = abs(math.degrees(math.atan2(math.sin(estimated - alpha), math.cos(estimated - alpha))))
        rows.append({
            "scene": label["scene"],
            "frame": label["frame"],
            "track_id": label["track_id"],
            "class": label["class"],
            "true_alpha_rad": alpha,
            "pred_cos": float(vector[0]),
            "pred_sin": float(vector[1]),
            "error_deg": error,
        })
    errors = np.array([row["error_deg"] for row in rows])
    summary = {
        "split": split,
        "checkpoint_epoch": checkpoint["epoch"],
        "vehicle_observations": len(rows),
        "circular_mae_deg": float(errors.mean()),
        "median_error_deg": float(np.median(errors)),
        "p90_error_deg": float(np.percentile(errors, 90)),
    }
    (run / f"eval_{split}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (run / f"predictions_{split}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
