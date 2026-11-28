"""Paired, track-clustered analysis of a validation-frozen student recipe."""

import json
from collections import defaultdict

import numpy as np

from angle_distill_v5 import RUN, write_json

SEEDS = (42, 7, 123)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired(first, second):
    differences = []
    for seed_a, seed_b in zip(first, second):
        keys_a = [(r["scene"], int(r["frame"]), str(r["track_id"])) for r in seed_a]
        keys_b = [(r["scene"], int(r["frame"]), str(r["track_id"])) for r in seed_b]
        assert keys_a == keys_b
        differences.append(
            [b["shape_mae_m"] - a["shape_mae_m"] for a, b in zip(seed_a, seed_b)]
        )
    mean_difference = np.mean(differences, axis=0)
    groups = defaultdict(list)
    for row, value in zip(first[0], mean_difference):
        groups[(row["scene"], str(row["track_id"]))].append(value)
    sums = np.array([np.sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(groups), size=(5000, len(groups)))
    draws = sums[indices].sum(1) / counts[indices].sum(1)
    return dict(
        second_minus_first_m=float(mean_difference.mean()),
        track_cluster_interval_95_m=np.percentile(draws, [2.5, 97.5]).tolist(),
        improved_tracks=int(np.sum(sums < 0)),
        tracks=len(groups),
        equal_track_mean_difference_m=float(np.mean(sums / counts)),
    )


def main():
    selection = read(RUN / "frozen_selection.json")
    results = {}
    for split in ["val", "test", "right"] + selection.get("extra_splits", []):
        stats, vehicles = {}, {}
        for label, pattern in selection["models"].items():
            folders = [RUN / pattern.format(seed=seed) for seed in SEEDS]
            summaries = [read(folder / f"eval_{split}.json") for folder in folders]
            values = [r["shape_mae_m"] for r in summaries]
            vehicles[label] = [
                read(folder / f"vehicle_scores_{split}.json") for folder in folders
            ]
            stats[label] = dict(
                mean=float(np.mean(values)),
                std=float(np.std(values, ddof=1)),
                seeds=dict(zip(map(str, SEEDS), values)),
                difference1_mae_m=float(
                    np.mean([r["difference1_mae_m"] for r in summaries])
                ),
                difference8_mae_m=float(
                    np.mean([r["difference8_mae_m"] for r in summaries])
                ),
            )
        results[split] = dict(
            stats=stats,
            angle_vs_baseline=paired(vehicles["baseline"], vehicles["angle"]),
            angle_vs_plain=paired(vehicles["plain"], vehicles["angle"]),
        )
    test, right = results["test"]["stats"], results["right"]["stats"]
    gains = dict(
        test_vs_baseline=1 - test["angle"]["mean"] / test["baseline"]["mean"],
        test_vs_plain=1 - test["angle"]["mean"] / test["plain"]["mean"],
        right_vs_baseline=1 - right["angle"]["mean"] / right["baseline"]["mean"],
        right_vs_plain=1 - right["angle"]["mean"] / right["plain"]["mean"],
        improved_test_seeds=sum(
            test["angle"]["seeds"][str(s)] < test["baseline"]["seeds"][str(s)]
            for s in SEEDS
        ),
    )
    criteria = dict(
        test_gain_at_least_5_percent=gains["test_vs_baseline"] >= 0.05,
        angle_specific_gain_at_least_2_percent=gains["test_vs_plain"] >= 0.02,
        majority_seeds_improve=gains["improved_test_seeds"] >= 2,
        additional_camera_improves=gains["right_vs_baseline"] > 0,
    )
    for split in selection.get("extra_splits", []):
        extra = results[split]["stats"]
        gains[f"{split}_vs_baseline"] = (
            1 - extra["angle"]["mean"] / extra["baseline"]["mean"]
        )
        gains[f"{split}_vs_plain"] = 1 - extra["angle"]["mean"] / extra["plain"]["mean"]
        criteria[f"{split}_improves"] = gains[f"{split}_vs_baseline"] > 0
    write_json(
        RUN / "final_analysis.json",
        dict(
            frozen_selection=selection,
            results=results,
            relative_gains=gains,
            criteria=criteria,
            meets_operational_target=all(criteria.values()),
        ),
    )
    print(json.dumps(dict(relative_gains=gains, criteria=criteria), indent=2))


if __name__ == "__main__":
    main()
