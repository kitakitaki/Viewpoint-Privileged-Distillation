"""Display geometry-derived labels and their training coverage."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ray_shape_v8 import RUN, RealData, RoadData, read_json


def main():
    labels = {
        (r["car"], r["frame"]): r
        for r in read_json(RUN / "geometric_angles.json")["rows"]
    }
    real = RealData()
    road = RoadData()
    records = [real.rows[i] for i in real.indices]
    alphas = np.array([labels[(r["car"], r["frame"])]["alpha_rad"] for r in records])
    road_alphas = np.array([float(r["alpha_rad"]) for r in road.rows])
    bins = np.linspace(-np.pi, np.pi, 17)
    counts_real, _ = np.histogram(alphas, bins)
    counts_road, _ = np.histogram(road_alphas, bins)
    order = np.argsort(alphas)
    ids = order[np.linspace(0, len(order) - 1, 12).astype(int)]
    fig, axes = plt.subplots(3, 4, figsize=(12, 10))
    for ax, i in zip(axes.flat, ids):
        x, _, _, _ = real[int(i)]
        ax.imshow(x[:3].permute(1, 2, 0))
        ax.set_title(f"derived alpha {np.degrees(alphas[i]):+.1f} deg")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RUN / "geometric_angle_examples.png", dpi=130)
    plt.close(fig)
    (RUN / "angle_coverage.json").write_text(
        json.dumps(
            dict(
                bins_degrees=np.degrees(bins).tolist(),
                real_training_counts=counts_real.tolist(),
                road_training_counts=counts_road.tolist(),
                note="derived real labels use reconstructed axes and checked forward signs; not author labels",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            dict(real_counts=counts_real.tolist(), road_counts=counts_road.tolist())
        )
    )


if __name__ == "__main__":
    main()
