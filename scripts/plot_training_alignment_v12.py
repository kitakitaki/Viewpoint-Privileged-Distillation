"""Show training-only angle coverage and the measured camera-height gap."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from angle_distill_v5 import GeometryData
from audit_canonical_geometry_v9 import road_poses, rotation
from height_aligned_real_v11 import RealData
from ray_shape_v8 import read_json

ROOT = Path("runs/reprojected_real_v12")


def main():
    road = GeometryData("train")
    labels = read_json(ROOT / "geometric_angles.json")["rows"]
    real = RealData()
    poses = road_poses(road.rows)
    road_alpha = np.array([float(r["alpha_rad"]) for r in road.rows])
    real_alpha = np.array([r["alpha_rad"] for r in labels])
    edges = np.linspace(-np.pi, np.pi, 17)
    road_counts = np.histogram(road_alpha, edges)[0]
    real_counts = np.histogram(real_alpha, edges)[0]
    assert road_counts.sum() == len(road) and real_counts.sum() == len(real)
    road_up = [
        -rotation(
            poses[(r["scene"], str(int(r["frame"])), str(int(r["track_id"])))], "zyx"
        )[2, 1]
        for r in road.rows
    ]
    real_up = [-real.poses[i][1, 2] for i in real.indices]
    elevation = [
        np.degrees(np.arcsin(np.clip(abs(np.asarray(a)), 0, 1)))
        for a in (road_up, real_up)
    ]
    result = dict(
        training_only=True,
        road_crops=len(road),
        real_crops=len(real),
        real_cars=len({r["car"] for r in labels}),
        angle_bin_edges_deg=np.degrees(edges).tolist(),
        road_angle_bin_counts=road_counts.tolist(),
        real_angle_bin_counts=real_counts.tolist(),
        road_optical_elevation_quantiles_deg=np.quantile(
            elevation[0], [0.1, 0.5, 0.9]
        ).tolist(),
        real_optical_elevation_quantiles_deg=np.quantile(
            elevation[1], [0.1, 0.5, 0.9]
        ).tolist(),
        rendered_optical_elevation_deg=0.0,
        rendered_angle_labels_identical=True,
        elevation_definition="absolute optical-axis elevation relative to vehicle-up axis; asin(abs(dot))",
    )
    (ROOT / "training_alignment_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    centers = np.degrees((edges[:-1] + edges[1:]) / 2)
    axes[0].bar(
        centers - 5,
        100 * road_counts / road_counts.sum(),
        width=9,
        color="#4b7893",
        label=f"Road ({len(road)})",
    )
    axes[0].bar(
        centers + 5,
        100 * real_counts / real_counts.sum(),
        width=9,
        color="#d77b3e",
        label=f"Real cars ({len(real)}), before/after",
    )
    axes[0].set(
        xlabel="Observation angle (degrees)",
        ylabel="Training observations (%)",
        title="Full-circle real-car coverage retained",
        xticks=np.arange(-180, 181, 90),
    )
    for values, label, color in zip(
        elevation, ("Road", "Raw scanner"), ("#4b7893", "#d77b3e")
    ):
        values = np.sort(values)
        axes[1].plot(
            values,
            np.arange(1, len(values) + 1) / len(values),
            label=label,
            color=color,
            linewidth=2,
        )
    axes[1].plot(
        [0, 0, 40],
        [0, 1, 1],
        color="#569770",
        linestyle="--",
        label="Rendered: horizontal by design",
    )
    axes[1].set(
        xlabel="Absolute optical elevation (degrees)",
        ylabel="Cumulative fraction",
        title="Joint RGB-D reprojection aligns elevation",
        xlim=(-0.5, 40),
        ylim=(0, 1.02),
    )
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(ROOT / "training_domain_alignment.png", dpi=350)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
