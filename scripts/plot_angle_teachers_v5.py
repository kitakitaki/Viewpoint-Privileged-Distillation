"""Plot fixed angularly spread validation examples and teacher replication."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from angle_distill_v5 import GeometryData, RUN


def main():
    records = json.loads((RUN / "teacher_results.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, seed in enumerate((42, 7, 123)):
        values = [
            records[str(seed)][mode]["test"]["shape_mae_m"] for mode in ("B", "D")
        ]
        ax.plot([0, 1], values, "o-", label=f"Seed {seed}", linewidth=1.5)
    ax.set_xticks([0, 1], ["No-angle teacher", "True-angle teacher"])
    ax.set_ylabel("Vehicle shape MAE (m)")
    ax.set_ylim(0.20, 0.42)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RUN / "teacher_replication.png", dpi=220)
    plt.close(fig)

    data = GeometryData("val")
    angles = np.array([float(r["alpha_rad"]) for r in data.rows]) * 180 / np.pi
    # Example choice uses only angular proximity, not prediction error.
    ids = [int(np.argmin(abs(angles - a))) for a in (-120, -60, 120)]
    arrays = {
        mode: np.load(RUN / f"teacher_{mode}_seed42/shape_val.npy", mmap_mode="r")
        for mode in ("B", "D")
    }
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
    metadata = []
    for row, index in enumerate(ids):
        x, truth, valid, _ = data[index]
        mask = valid.numpy() > 0
        truth = truth.numpy()
        panels = [
            x[:3].numpy().transpose(1, 2, 0),
            truth,
            arrays["B"][index],
            arrays["D"][index],
        ]
        errors = {
            mode: float(np.abs(arrays[mode][index][mask] - truth[mask]).mean())
            for mode in arrays
        }
        metadata.append(
            dict(
                index=index,
                angle_deg=float(angles[index]),
                errors_m=errors,
                selection="Nearest to a fixed angle; no error-based selection",
            )
        )
        for col, value in enumerate(panels):
            if col == 0:
                axes[row, col].imshow(value)
                title = f"RGB, alpha={angles[index]:.0f} deg"
            else:
                axes[row, col].imshow(
                    np.ma.masked_where(~mask, value), cmap="coolwarm", vmin=-3, vmax=3
                )
                title = [
                    "",
                    "Reference shape",
                    f"B: {errors['B']:.3f} m",
                    f"D: {errors['D']:.3f} m",
                ][col]
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis("off")
    fig.suptitle("Validation examples: shared shape scale -3 to +3 m")
    fig.tight_layout()
    fig.savefig(RUN / "teacher_examples.png", dpi=200)
    (RUN / "teacher_examples.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
