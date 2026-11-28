"""Report frozen validation and holdouts with track-clustered differences."""

import json

import numpy as np

from analyze_angle_distill_v5 import paired
from fusion_student_v12 import ROOT

SEEDS = (42, 7, 123)
SOURCES = ("base", "none", "vkitti", "real")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def analyze(split):
    metrics, observations = {}, {}
    for source in SOURCES:
        folders = [ROOT / "frozen_fusion" / f"{source}_seed{seed}" for seed in SEEDS]
        scores = [read(folder / f"eval_{split}.json") for folder in folders]
        values = [r["shape_mae_m"] for r in scores]
        observations[source] = [
            read(folder / f"vehicle_scores_{split}.json") for folder in folders
        ]
        metrics[source] = dict(
            mean_shape_mae_m=float(np.mean(values)),
            sample_std_shape_mae_m=float(np.std(values, ddof=1)),
            seed_shape_mae_m=dict(zip(map(str, SEEDS), values)),
            observations=scores[0]["observations"],
            tracks=scores[0]["tracks"],
            difference1_mae_m=float(np.mean([r["difference1_mae_m"] for r in scores])),
            difference8_mae_m=float(np.mean([r["difference8_mae_m"] for r in scores])),
        )
    comparisons = {}
    for source in SOURCES[:-1]:
        comparisons[source] = dict(
            **paired(observations[source], observations["real"]),
            relative_reduction=1
            - metrics["real"]["mean_shape_mae_m"] / metrics[source]["mean_shape_mae_m"],
            improved_seeds=sum(
                metrics["real"]["seed_shape_mae_m"][str(seed)]
                < metrics[source]["seed_shape_mae_m"][str(seed)]
                for seed in SEEDS
            ),
        )
    return dict(metrics=metrics, comparisons=comparisons)


def main():
    conditions = ["val", "view30right", "overcast", "test", "right", "view15right"]
    present = [
        split
        for split in conditions
        if all(
            (
                ROOT / "frozen_fusion" / f"{source}_seed{seed}" / f"eval_{split}.json"
            ).exists()
            for seed in SEEDS
            for source in SOURCES
        )
    ]
    result = dict(
        results={split: analyze(split) for split in present},
        fresh_conditions=["view30right", "overcast"],
        coefficient=0.25,
        model_inputs=["RGB", "D0/80", "mask"],
        angle_at_inference=False,
        observation="All test conditions depict the same Scene20; views and weather are condition generalization, not new geographic scenes",
    )
    (ROOT / "final_analysis.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
