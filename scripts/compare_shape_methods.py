"""Compare matched vehicle refiners while treating each track as a cluster."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


RUNS = Path("runs")
ANGLES = np.arange(-180, 181, 45)


def read_scores(mode: str, split: str, scope: str, version: str) -> dict[tuple[str, str, str], dict]:
    filename = f"fused_vehicle_scores_{split}.csv" if scope == "fused" else f"vehicle_scores_{split}.csv"
    directory = f"shape_refiner_v2_{mode}" if version == "v2" else f"shape_refiner_{mode}"
    path = RUNS / directory / filename
    with path.open(newline="", encoding="utf-8") as source:
        return {
            (row["scene"], row["frame"], row["track_id"]): row
            for row in csv.DictReader(source)
        }


def cluster_interval(differences: np.ndarray, tracks: np.ndarray) -> list[float]:
    groups = [differences[tracks == track] for track in np.unique(tracks)]
    rng = np.random.default_rng(42)
    sampled = np.empty(10000)
    for iteration in range(len(sampled)):
        chosen = rng.integers(0, len(groups), len(groups))
        sampled[iteration] = np.concatenate([groups[i] for i in chosen]).mean()
    return [float(value) for value in np.quantile(sampled, [0.025, 0.975])]


def main() -> None:
    split = sys.argv[1]
    scope = sys.argv[2] if len(sys.argv) > 2 else "roi"
    version = sys.argv[3] if len(sys.argv) > 3 else "v1"
    filename = f"fused_vehicle_scores_{split}.csv" if scope == "fused" else f"vehicle_scores_{split}.csv"
    modes = [mode for mode in "BCDE" if (RUNS / (f"shape_refiner_v2_{mode}" if version == "v2" else f"shape_refiner_{mode}") / filename).exists()]
    rows = {mode: read_scores(mode, split, scope, version) for mode in modes}
    keys = sorted(rows["B"])
    assert all(set(rows[mode]) == set(keys) for mode in modes[1:])
    scores = {
        mode: np.array([float(rows[mode][key]["refined_shape_mae_m"]) for key in keys])
        for mode in modes
    }
    tracks = np.array([f"{scene}:{track}" for scene, _, track in keys])
    if scope == "fused":
        with Path("data/manifests/vehicles.csv").open(newline="", encoding="utf-8") as source:
            labels = {(row["scene"], row["frame"], row["track_id"]): float(row["alpha_rad"])
                      for row in csv.DictReader(source) if row["split"] == split}
        angles = np.rad2deg([labels[key] for key in keys])
    else:
        angles = np.rad2deg([float(rows["B"][key]["alpha_rad"]) for key in keys])
    result = {
        "split": split,
        "scope": scope,
        "version": version,
        "observations": len(keys),
        "tracks": len(np.unique(tracks)),
        "shape_mae_m": {mode: float(values.mean()) for mode, values in scores.items()},
        "comparisons": {},
        "view_bins": [],
    }
    for mode in modes[1:]:
        differences = scores[mode] - scores["B"]
        per_track = [float(differences[tracks == track].mean()) for track in np.unique(tracks)]
        result["comparisons"][f"{mode}-B"] = {
            "frame_weighted_difference_m": float(differences.mean()),
            "equal_track_difference_m": float(np.mean(per_track)),
            "track_cluster_bootstrap_95pct_m": cluster_interval(differences, tracks),
            "tracks_improved": sum(value < 0 for value in per_track),
            "tracks_worsened": sum(value > 0 for value in per_track),
        }
    for left, right in zip(ANGLES[:-1], ANGLES[1:]):
        selected = (angles >= left) & (angles < right)
        if selected.sum() == 0:
            continue
        result["view_bins"].append({
            "range_degrees": [int(left), int(right)],
            "observations": int(selected.sum()),
            "tracks": len(np.unique(tracks[selected])),
            **{f"{mode}_mae_m": float(scores[mode][selected].mean()) for mode in modes},
        })
    suffix = ("_fused" if scope == "fused" else "") + ("_v2" if version == "v2" else "")
    path = RUNS / f"shape_comparison_{split}{suffix}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
