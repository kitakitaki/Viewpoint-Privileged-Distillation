"""Summarize frozen real-shape tests by training seed and vehicle identity."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/real_shape_evaluation")
SEEDS = (42, 7, 123)
SOURCES = ("base", "none", "vkitti", "real")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    results, observations = {}, {}
    for source in SOURCES:
        scores = [read(ROOT / "v8" / f"{source}_seed{s}_test.json") for s in SEEDS]
        rows = [
            read(ROOT / "v8" / f"{source}_seed{s}_test_vehicles.json") for s in SEEDS
        ]
        keys = [(r["car"], r["frame"]) for r in rows[0]]
        assert all([(r["car"], r["frame"]) for r in other] == keys for other in rows)
        observations[source] = rows
        results[source] = {
            metric: dict(
                mean=float(np.mean([s[metric] for s in scores])),
                sample_std=float(np.std([s[metric] for s in scores], ddof=1)),
                seeds={str(seed): s[metric] for seed, s in zip(SEEDS, scores)},
            )
            for metric in (
                "normalized_shape_mae",
                "shape_correlation",
                "depth_order_accuracy",
            )
        }
        results[source]["vehicles"] = {}
        for car in sorted({r["car"] for r in rows[0]}):
            per_seed = [
                float(
                    np.mean(
                        [r["normalized_shape_mae"] for r in group if r["car"] == car]
                    )
                )
                for group in rows
            ]
            results[source]["vehicles"][car] = dict(
                views=sum(r["car"] == car for r in rows[0]),
                normalized_shape_mae=float(np.mean(per_seed)),
                sample_std_across_seeds=float(np.std(per_seed, ddof=1)),
                seed_values=per_seed,
            )
    comparisons = {}
    for control in SOURCES[:-1]:
        real_values = list(results["real"]["normalized_shape_mae"]["seeds"].values())
        control_values = list(
            results[control]["normalized_shape_mae"]["seeds"].values()
        )
        relative = (
            1
            - results["real"]["normalized_shape_mae"]["mean"]
            / results[control]["normalized_shape_mae"]["mean"]
        )
        comparisons[control] = dict(
            relative_normalized_shape_reduction=relative,
            improved_seeds=sum(a < b for a, b in zip(real_values, control_values)),
            per_vehicle={
                car: dict(
                    real_minus_control=record["normalized_shape_mae"]
                    - results[control]["vehicles"][car]["normalized_shape_mae"],
                    views=record["views"],
                )
                for car, record in results["real"]["vehicles"].items()
            },
        )
    summary = dict(
        results=results,
        comparisons=comparisons,
        vehicles=2,
        views=60,
        scope="held-out scanner-captured passenger cars; identity-disjoint split",
        independent_unit="vehicle identity; correlated frames are not independent vehicles",
        model_selection="All v8 weights and .25 fusion selected on Scene18 before scanner test scoring",
        uncertainty="Sample standard deviations describe training seeds; no two-car population confidence interval",
    )
    (ROOT / "final_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    kitti = read(Path("runs/kitti_real_evaluation/final_analysis.json"))["results"]
    road = read(Path("runs/realcar_shape_v8/final_analysis.json"))
    # Build the second domain from authoritative per-run metrics, avoiding a
    # dependency on the older analysis file's presentation schema.
    virtual = {}
    for source in SOURCES:
        values = [
            read(
                Path("runs/realcar_shape_v8/frozen_fusion")
                / f"{source}_seed{s}"
                / "eval_test.json"
            )["shape_mae_m"]
            for s in SEEDS
        ]
        virtual[source] = (float(np.mean(values)), float(np.std(values, ddof=1)))
    panels = [
        (
            "3DRealCar: 2 held-out cars / 60 views",
            "Normalized shape MAE",
            [
                (
                    results[s]["normalized_shape_mae"]["mean"],
                    results[s]["normalized_shape_mae"]["sample_std"],
                )
                for s in SOURCES
            ],
        ),
        (
            "Virtual KITTI 2: Scene20 left",
            "Shape MAE (m)",
            [virtual[s] for s in SOURCES],
        ),
        (
            "KITTI: 119 cars / 53 frames",
            "Sparse-point shape MAE (m)",
            [
                (kitti[s]["mean_shape_mae_m"], kitti[s]["std_shape_mae_m"])
                for s in SOURCES
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (title, ylabel, values) in zip(axes, panels):
        ax.bar(
            np.arange(4),
            [v[0] for v in values],
            yerr=[v[1] for v in values],
            capsize=3,
            color=["#8c8c8c", "#c5b37e", "#5085a5", "#c95541"],
        )
        ax.set_xticks(
            np.arange(4), ["Base", "No extra", "Extra road", "Real cars"], rotation=20
        )
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Frozen models, three training seeds; error bars = sample standard deviation",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(ROOT / "cross_domain_results.png", dpi=200)
    print(
        json.dumps(
            dict(
                comparisons=comparisons,
                results={s: results[s]["normalized_shape_mae"] for s in SOURCES},
            )
        )
    )


if __name__ == "__main__":
    main()
