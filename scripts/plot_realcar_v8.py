"""Plot measured view coverage and seed-42 validation diagnostics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fusion_student_v8 import ROOT, candidate_folder


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    coverage = read(ROOT / "angle_coverage.json")
    road = np.array(coverage["road_training_counts"], dtype=float)
    real = np.array(coverage["real_training_counts"], dtype=float)
    # Histogram bins have edges at -pi; alpha -> pi-alpha mirrors bin j to 7-j.
    mirror = (7 - np.arange(16)) % 16
    road_aug = (road + road[mirror]) / 2
    real_aug = (real + real[mirror]) / 2
    centers = np.array(coverage["bins_degrees"][:-1]) + 11.25
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for values, offset, label, color in (
        (road, -6, "Road, original", "#a8b3bd"),
        (road_aug, 0, "Road, with reflection", "#447c9e"),
        (real_aug, 6, "Real, with reflection", "#d08040"),
    ):
        axes[0].bar(
            centers + offset,
            100 * values / values.sum(),
            width=6,
            label=label,
            color=color,
        )
    axes[0].set(
        xlabel="Observation angle (degrees)",
        ylabel="Training views (%)",
        title="Training-only angle coverage",
        xticks=[-180, -90, 0, 90, 180],
    )
    axes[0].legend(fontsize=7)
    sources = ["none", "vkitti", "real"]
    labels = ["No auxiliary", "Extra road", "Real cars"]
    colors = ["#8b9da8", "#447c9e", "#d08040"]
    diagnostics = [
        read(candidate_folder(42, source) / "view_diagnostic_best.json")["diagnostics"]
        for source in sources
    ]
    x = np.arange(2)
    for i, (values, label, color) in enumerate(zip(diagnostics, labels, colors)):
        height = [
            values[d]["mean_angle_error_deg"]
            for d in ("road_validation", "real_validation")
        ]
        bars = axes[1].bar(
            x + (i - 1) * 0.24, height, width=0.24, label=label, color=color
        )
        axes[1].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[1].set(
        xticks=x,
        xticklabels=["Road validation", "Unseen real vehicles"],
        ylabel="Mean angle error (degrees)",
        title="Training-only view head, seed 42",
        ylim=(0, 105),
    )
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "view_coverage_diagnostic.png", dpi=200)
    fig.savefig(ROOT / "view_coverage_diagnostic.pdf")
    plt.close(fig)
    interpolation = read(ROOT / "interpolation_seed42/results.json")
    rows = [r for r in interpolation if r["family"] == "joint_view_shape"]
    base = 0.16103517543805304
    values = {
        r["source"]: next(
            s["shape_mae_m"]
            for s in r["output_interpolation"]
            if s["coefficient"] == 0.25
        )
        for r in rows
    }
    fig, ax = plt.subplots(figsize=(6, 3.4))
    improvement = [(base - values[s]) * 1000 for s in sources]
    bars = ax.bar(labels, improvement, color=colors)
    ax.bar_label(bars, fmt="%.3f mm")
    ax.set(
        ylabel="Reduction from original shape MAE (mm)",
        title="Fixed 0.25 output fusion, Scene18, seed 42",
        ylim=(0, 2.1),
    )
    fig.tight_layout()
    fig.savefig(ROOT / "fusion_validation_pilot.png", dpi=200)
    plt.close(fig)
    print(
        json.dumps(
            dict(
                real_gain_vs_original_m=base - values["real"],
                real_gain_vs_extra_road_m=values["vkitti"] - values["real"],
                views_after_reflection="original histogram plus its reflected counterpart, divided by two",
            )
        )
    )


if __name__ == "__main__":
    main()
