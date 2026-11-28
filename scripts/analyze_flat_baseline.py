"""Compare learned vehicle shape against the necessary flat-depth control."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


RUNS = Path("runs")


def load(path: Path) -> dict[tuple[str, str, str], dict]:
    with path.open(newline="", encoding="utf-8") as source:
        return {(row["scene"], row["frame"], row["track_id"]): row for row in csv.DictReader(source)}


def summarize(keys: list[tuple[str, str, str]], flat: dict, learned: dict) -> dict:
    return {
        "observations": len(keys),
        "tracks": len({(scene, track) for scene, _, track in keys}),
        "flat_shape_mae_m": float(np.mean([float(flat[key]["flat_shape_mae_m"]) for key in keys])),
        "learned_shape_mae_m": float(np.mean([float(learned[key]["refined_shape_mae_m"]) for key in keys])),
        "flat_better_fraction": float(np.mean([float(flat[key]["flat_shape_mae_m"]) < float(learned[key]["refined_shape_mae_m"]) for key in keys])),
    }


def main() -> None:
    split = sys.argv[1]
    flat = load(RUNS / "flat_vehicle_baseline" / f"vehicle_scores_{split}.csv")
    result = {"split": split, "modes": {}}
    for mode in "BC":
        path = RUNS / f"shape_refiner_{mode}" / f"fused_vehicle_scores_{split}.csv"
        if not path.exists():
            continue
        learned = load(path)
        keys = sorted(flat)
        assert set(keys) == set(learned)
        groups = {
            "all": keys,
            "near_under_20m": [key for key in keys if float(flat[key]["mean_depth_m"]) < 20],
            "middle_20_to_40m": [key for key in keys if 20 <= float(flat[key]["mean_depth_m"]) < 40],
            "far_40m_plus": [key for key in keys if float(flat[key]["mean_depth_m"]) >= 40],
            "large_5000px_plus": [key for key in keys if int(flat[key]["valid_pixels"]) >= 5000],
        }
        result["modes"][mode] = {name: summarize(group, flat, learned) for name, group in groups.items()}
    output = RUNS / f"flat_comparison_{split}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
