"""Show every deployed depth branch on the saved RGB-only example."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from cache_v3_priors import crop
from depth_anything_v14 import ROOT, read


def main():
    folder = ROOT / "rgb_only_demo"
    meta = read(folder / "inference.json")
    final = np.load(folder / "final_depth_m.npy")
    prior = np.load(folder / "prior_depth_m.npy")
    samples = []
    for row in meta["vehicles"]:
        with np.load(folder / f"vehicle_{row['id']:02d}.npz") as saved:
            item = {k: saved[k] for k in saved.files}
        item["final"] = crop(final, row["box"])
        item["correction"] = crop(final - prior, row["box"])
        samples.append(item)
    shape_keys = ("student_shape_m", "real_branch_shape_m", "fused_shape_m")
    shape_values = np.concatenate(
        [s[k][s["mask"] > 0] for s in samples for k in shape_keys]
    )
    correction_values = np.concatenate(
        [s["correction"][s["mask"] > 0] for s in samples]
    )
    shape_limit = max(0.01, float(np.abs(np.percentile(shape_values, [1, 99])).max()))
    correction_limit = max(0.01, float(np.percentile(np.abs(correction_values), 99)))
    columns = (
        ("RGB", "rgb"),
        ("Predicted car mask", "mask"),
        ("Prior depth (m)", "prior_depth_m"),
        ("D-student shape (m)", "student_shape_m"),
        ("Real-branch shape (m)", "real_branch_shape_m"),
        ("0.75 / 0.25 shape (m)", "fused_shape_m"),
        ("Native correction (m)", "correction"),
        ("Final depth (m)", "final"),
    )
    fig, axes = plt.subplots(len(samples), len(columns), figsize=(23, 2.9 * len(samples)), squeeze=False)
    for index, sample in enumerate(samples):
        mask = sample["mask"] > 0
        for ax, (title, key) in zip(axes[index], columns):
            if key == "rgb":
                ax.imshow(sample[key])
            elif key == "mask":
                ax.imshow(sample[key], cmap="gray", vmin=0, vmax=1)
            else:
                value = np.ma.masked_where(~mask, sample[key])
                if key in ("prior_depth_m", "final"):
                    ax.imshow(value, cmap="magma", vmin=0, vmax=80)
                else:
                    limit = correction_limit if key == "correction" else shape_limit
                    ax.imshow(value, cmap="coolwarm", vmin=-limit, vmax=limit)
            ax.set_title(f"#{index + 1} {title}" if key == "rgb" else title, fontsize=10)
            ax.axis("off")
    fig.suptitle(
        f"Same scales across cars: depth 0..80 m; centered shape +/-{shape_limit:.2f} m; correction +/-{correction_limit:.2f} m\n"
        "Only RGB is supplied. Shapes are centered within the predicted mask; the fused residual is recentered at native resolution.",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(folder / "vehicle_stages.png", dpi=170)
    plt.close(fig)
    print("RGB_INTERMEDIATE_FIGURE_COMPLETE", len(samples))


if __name__ == "__main__":
    main()
