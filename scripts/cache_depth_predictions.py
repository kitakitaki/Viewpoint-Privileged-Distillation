"""Cache frozen 640x192 depth predictions for vehicle refinement training."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from train_depth_baseline import DepthNet, FrameDataset


MANIFEST = Path("data/manifests/frames.csv")
OUTPUT = Path("data/depth_baseline_predictions")
CHECKPOINT = Path("runs/depth_baseline_v1/best.pt")


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthNet().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=False)["model"])
    model.eval()
    for split in ("train", "val", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        dataset = FrameDataset(split)
        for index, row in enumerate(split_rows):
            image, _ = dataset[index]
            with torch.no_grad():
                depth = model(image[None].to(device))[0, 0].cpu().numpy()
            destination = OUTPUT / row["scene"] / f"depth_{int(row['frame']):05d}.npy"
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, depth.astype(np.float32))
            if (index + 1) % 200 == 0:
                print(f"{split}: {index + 1}/{len(split_rows)}", flush=True)


if __name__ == "__main__":
    main()
