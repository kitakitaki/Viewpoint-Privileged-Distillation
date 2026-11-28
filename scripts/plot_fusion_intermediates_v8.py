"""Show the actual per-instance outputs saved by RGB-only inference."""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("runs/realcar_shape_v8/rgb_only_demo")
    )
    root = parser.parse_args().root
    files = sorted(root.glob("vehicle_*.npz"))
    samples = []
    for path in files:
        with np.load(path) as f:
            samples.append({k: f[k] for k in f.files})
    shape_limit = max(
        float(np.quantile(np.abs(s[k][s["mask"] > 0]), 0.99))
        for s in samples
        for k in ("original_shape_m", "real_branch_shape_m", "fused_shape_m")
    )
    delta_limit = max(
        float(
            np.quantile(np.abs(s["weighted_real_contribution_m"][s["mask"] > 0]), 0.99)
        )
        for s in samples
    )
    fig, axes = plt.subplots(
        len(samples), 7, figsize=(18, 3.7 * len(samples)), squeeze=False
    )
    titles = [
        "RGB",
        "Mask",
        "Prior depth (m)",
        "Original shape (m)",
        "Real branch shape (m)",
        "Fused shape (m)",
        "0.25 x (real - original) (m)",
    ]
    for row, (sample, file) in enumerate(zip(samples, files)):
        maps = [
            sample["rgb"],
            sample["mask"],
            sample["prior_depth_m"],
            sample["original_shape_m"],
            sample["real_branch_shape_m"],
            sample["fused_shape_m"],
            sample["weighted_real_contribution_m"],
        ]
        for col, (array, title) in enumerate(zip(maps, titles)):
            ax = axes[row, col]
            if col == 0:
                ax.imshow(array)
            elif col == 1:
                ax.imshow(array, cmap="gray", vmin=0, vmax=1)
            else:
                masked = np.ma.masked_where(sample["mask"] == 0, array)
                options = (
                    dict(cmap="magma", vmin=0, vmax=80)
                    if col == 2
                    else dict(
                        cmap="coolwarm",
                        vmin=-(delta_limit if col == 6 else shape_limit),
                        vmax=(delta_limit if col == 6 else shape_limit),
                    )
                )
                ax.imshow(masked, **options)
                ax.set_facecolor("#dddddd")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(
            f"Instance {row+1}; offset {float(sample['mean_offset_m']):+.3f} m"
        )
    fig.suptitle(
        f"Shared scales: depth 0..80 m; centered shape +/-{shape_limit:.3f} m; contribution +/-{delta_limit:.3f} m\nNo ground truth or angle input",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=2.3, w_pad=1.1)
    fig.savefig(root / "vehicle_intermediates.png", dpi=160)


if __name__ == "__main__":
    main()
