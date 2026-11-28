"""Summarize frozen baseline vehicle-shape error by observation angle."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


RUN = Path("runs/depth_baseline_v1")
EDGES = list(range(-180, 181, 45))


def main() -> None:
    result = {}
    for split in ("val", "test"):
        bins: dict[int, list[float]] = defaultdict(list)
        with (RUN / f"vehicle_scores_{split}.csv").open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                degrees = math.degrees(float(row["alpha_rad"]))
                index = min(7, max(0, int((degrees + 180) // 45)))
                bins[index].append(float(row["shape_mae_m"]))
        result[split] = [
            {
                "angle_min_deg": EDGES[index],
                "angle_max_deg": EDGES[index + 1],
                "vehicles": len(bins[index]),
                "shape_mae_m": sum(bins[index]) / len(bins[index]) if bins[index] else None,
            }
            for index in range(8)
        ]
    (RUN / "view_bins.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
