"""Predict each training scene's angles using a head trained on the other scenes."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from train_viewpoint import BATCH, VehicleDataset, ViewpointNet


RUN = Path("runs/viewpoint_oof")
SCENES = ("Scene01", "Scene02", "Scene06")


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    dataset = VehicleDataset("train")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions = []
    fold_metrics = []
    for heldout in SCENES:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        fit_ids = [i for i, row in enumerate(dataset.rows) if row["scene"] != heldout]
        predict_ids = [i for i, row in enumerate(dataset.rows) if row["scene"] == heldout]
        fit = DataLoader(Subset(dataset, fit_ids), batch_size=BATCH, shuffle=True, num_workers=0)
        predict = DataLoader(Subset(dataset, predict_ids), batch_size=BATCH, num_workers=0)
        model = ViewpointNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        model.train()
        for images, directions in fit:
            images, directions = images.to(device), directions.to(device)
            optimizer.zero_grad(set_to_none=True)
            estimates = model(images)
            loss = (1 - (estimates * directions).sum(1)).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        fold_errors = []
        with torch.no_grad():
            vectors = np.concatenate([model(images.to(device)).cpu().numpy() for images, _ in predict])
        for index, vector in zip(predict_ids, vectors):
            label = dataset.rows[index]
            alpha = float(label["alpha_rad"])
            estimated = math.atan2(float(vector[1]), float(vector[0]))
            error = abs(math.degrees(math.atan2(math.sin(estimated - alpha), math.cos(estimated - alpha))))
            fold_errors.append(error)
            predictions.append({
                "scene": label["scene"],
                "frame": label["frame"],
                "track_id": label["track_id"],
                "pred_cos": float(vector[0]),
                "pred_sin": float(vector[1]),
                "error_deg": error,
            })
        fold_metrics.append({"heldout_scene": heldout, "observations": len(fold_errors),
                             "circular_mae_deg": float(np.mean(fold_errors))})
        print(json.dumps(fold_metrics[-1]), flush=True)
    with (RUN / "predictions_train.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    summary = {"folds": fold_metrics, "overall_circular_mae_deg": float(np.mean([row["error_deg"] for row in predictions]))}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
