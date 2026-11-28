"""Locate transfer differences by existing vehicle labels and training coverage."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("runs/reprojected_real_v12")
SOURCES = ("base", "none", "vkitti", "real")
SEEDS = (42, 7, 123)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    manifest = list(
        csv.DictReader(open("data/manifests/vehicles.csv", encoding="utf-8"))
    )
    labels = {(r["scene"], int(r["track_id"])): r["class"] for r in manifest}
    for folder in (
        "vkitti2_right_holdout",
        "vkitti2_view15right_holdout",
        "vkitti2_view30right_holdout",
        "vkitti2_overcast_holdout",
    ):
        for r in read(Path("data") / folder / "vehicles.json"):
            labels[(r["scene"], int(r["track_id"]))] = r["class_name"]
    edges = np.linspace(-np.pi, np.pi, 17)
    training = [r for r in manifest if r["split"] == "train"]
    counts = np.histogram([float(r["alpha_rad"]) for r in training], edges)[0]
    rare = counts <= 50
    results = {}
    for split in read(ROOT / "final_analysis.json")["results"]:
        rows, errors = {}, {}
        for source in SOURCES:
            rows[source] = [
                read(
                    ROOT
                    / "frozen_fusion"
                    / f"{source}_seed{seed}"
                    / f"vehicle_scores_{split}.json"
                )
                for seed in SEEDS
            ]
            errors[source] = np.asarray(
                [[r["shape_mae_m"] for r in group] for group in rows[source]]
            )
        reference = rows["real"][0]
        key = lambda group: [
            (r["scene"], int(r["frame"]), int(r["track_id"])) for r in group
        ]
        assert all(
            key(group) == key(reference) for source in SOURCES for group in rows[source]
        )
        types = np.array([labels[(r["scene"], int(r["track_id"]))] for r in reference])
        bins = np.clip(
            np.searchsorted(
                edges, [float(r["alpha_rad"]) for r in reference], side="right"
            )
            - 1,
            0,
            15,
        )
        groups = {name: types == name for name in sorted(set(types))}
        groups.update(rare_train_angle=rare[bins], common_train_angle=~rare[bins])
        groups.update({f"angle_bin_{i:02d}": bins == i for i in range(16)})
        report = {}
        for name, mask in groups.items():
            if not mask.any():
                continue
            means = {
                source: float(values[:, mask].mean())
                for source, values in errors.items()
            }
            report[name] = dict(
                observations=int(mask.sum()),
                means_m=means,
                real_minus_none_m=means["real"] - means["none"],
                real_improved_seeds_vs_none=int(
                    (
                        errors["real"][:, mask].mean(1)
                        < errors["none"][:, mask].mean(1)
                    ).sum()
                ),
            )
        results[split] = report
    output = dict(
        role="exploratory subgroup diagnosis; observation-weighted primary scores unchanged",
        rare_rule="training counts <=50 in the existing sixteen equal angular bins; no score-based threshold selection",
        training_bin_counts=counts.tolist(),
        results=results,
    )
    (ROOT / "view_type_diagnostic.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                split: {
                    name: record
                    for name, record in groups.items()
                    if not name.startswith("angle_bin")
                }
                for split, groups in results.items()
            }
        )
    )


if __name__ == "__main__":
    main()
