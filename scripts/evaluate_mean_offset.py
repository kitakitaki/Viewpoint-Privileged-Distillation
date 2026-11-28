"""Save shared mean-depth corrections for B/C full-frame evaluation."""

from __future__ import annotations

import csv
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_mean_offset import BATCH, RUN, MeanDataset, MeanOffsetNet


def main() -> None:
    split = sys.argv[1]
    dataset = MeanDataset(split)
    loader = DataLoader(dataset, batch_size=BATCH, num_workers=0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(RUN / "best.pt", map_location=device, weights_only=False)
    model = MeanOffsetNet().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    predictions = []
    with torch.no_grad():
        for images, _ in loader:
            predictions.extend(model(images.to(device)).cpu().tolist())
    targets = np.array([float(row["mean_target_m"]) for row in dataset.rows])
    predicted = np.array(predictions)
    summary = {
        "split": split, "checkpoint_epoch": checkpoint["epoch"], "observations": len(predictions),
        "baseline_mean_mae_m": float(np.abs(targets).mean()),
        "corrected_mean_mae_m": float(np.abs(predicted - targets).mean()),
    }
    (RUN / f"eval_{split}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (RUN / f"predictions_{split}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["scene", "frame", "track_id", "mean_target_m", "predicted_offset_m"])
        writer.writeheader()
        for row, estimate in zip(dataset.rows, predictions):
            writer.writerow({"scene": row["scene"], "frame": row["frame"], "track_id": row["track_id"],
                             "mean_target_m": row["mean_target_m"], "predicted_offset_m": estimate})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
