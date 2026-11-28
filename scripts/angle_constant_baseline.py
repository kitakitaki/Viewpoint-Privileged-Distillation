"""Circular-mean angle baseline fitted only on the training scenes."""

import csv
import math
from pathlib import Path

import numpy as np


with Path("data/manifests/vehicles.csv").open(newline="", encoding="utf-8") as source:
    rows = list(csv.DictReader(source))
train = np.array([float(row["alpha_rad"]) for row in rows if row["split"] == "train"])
constant = math.atan2(np.sin(train).mean(), np.cos(train).mean())
print(f"training circular mean: {math.degrees(constant):.2f} degrees")
for split in ("train", "val", "test"):
    angles = np.array([float(row["alpha_rad"]) for row in rows if row["split"] == split])
    errors = np.abs(np.rad2deg(np.arctan2(np.sin(angles - constant), np.cos(angles - constant))))
    print(f"{split}: {len(angles)} observations, MAE {errors.mean():.2f} degrees")
