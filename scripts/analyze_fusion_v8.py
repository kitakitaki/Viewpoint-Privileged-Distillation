"""Three-seed and track-paired reporting for the frozen real-data experiment."""

import json

import numpy as np

from analyze_angle_distill_v5 import paired
from fusion_student_v8 import ROOT

SEEDS = (42, 7, 123)
SOURCES = ("base", "none", "vkitti", "real")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analyze(split):
    metrics, observations = {}, {}
    for source in SOURCES:
        folders = [ROOT / "frozen_fusion" / f"{source}_seed{seed}" for seed in SEEDS]
        scores = [read(f / f"eval_{split}.json") for f in folders]
        values = [r["shape_mae_m"] for r in scores]
        observations[source] = [
            read(f / f"vehicle_scores_{split}.json") for f in folders
        ]
        metrics[source] = dict(
            mean_shape_mae_m=float(np.mean(values)),
            std_shape_mae_m=float(np.std(values, ddof=1)),
            seed_shape_mae_m=dict(zip(map(str, SEEDS), values)),
            observations=scores[0]["observations"],
            tracks=scores[0]["tracks"],
            difference1_mae_m=float(np.mean([r["difference1_mae_m"] for r in scores])),
            difference8_mae_m=float(np.mean([r["difference8_mae_m"] for r in scores])),
        )
    comparisons = {}
    for source in SOURCES[:-1]:
        comparison = paired(observations[source], observations["real"])
        comparison["relative_reduction"] = (
            1
            - metrics["real"]["mean_shape_mae_m"] / metrics[source]["mean_shape_mae_m"]
        )
        comparison["improved_seeds"] = sum(
            metrics["real"]["seed_shape_mae_m"][str(seed)]
            < metrics[source]["seed_shape_mae_m"][str(seed)]
            for seed in SEEDS
        )
        comparisons[f"real_vs_{source}"] = comparison
    return dict(metrics=metrics, comparisons=comparisons)


def main():
    results = {
        split: analyze(split) for split in ("val", "test", "right", "view15right")
    }
    independent = ("test", "right", "view15right")
    consistency = {
        split: all(
            results[split]["comparisons"][f"real_vs_{source}"]["relative_reduction"] > 0
            for source in SOURCES[:-1]
        )
        for split in independent
    }
    summary = dict(
        results=results,
        independent_mean_improves_all_controls=consistency,
        coefficient=0.25,
        view15right_role="new reserved camera condition, unused during all recipe choices",
        validation_role="recipe selection, not independent evaluation",
        networks=dict(base=1, fused_controls_and_real=2),
        angle_used_at_inference=False,
    )
    (ROOT / "final_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
