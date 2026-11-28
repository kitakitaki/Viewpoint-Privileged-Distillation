"""Plot an aligned VKITTI2 RGB/depth/instance example for inspection."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1] / "references" / "vkitti2_examples"


def main() -> None:
    rgb = np.asarray(Image.open(ROOT / "rgb_00000.jpg").convert("RGB"))
    depth_m = np.asarray(Image.open(ROOT / "depth_00000.png"), dtype=np.float32) / 100.0
    instance = np.asarray(Image.open(ROOT / "instancegt_00000.png"))
    if rgb.shape[:2] != depth_m.shape or depth_m.shape != instance.shape:
        raise ValueError("RGB, depth, and instance mask dimensions differ")

    count = Counter(instance.ravel())
    instance_id = next(int(value) for value, _ in count.most_common() if value != 0)
    vehicle = instance == instance_id
    ys, xs = np.where(vehicle)
    x0, x1 = max(0, int(xs.min()) - 30), min(rgb.shape[1], int(xs.max()) + 31)
    y0, y1 = max(0, int(ys.min()) - 25), min(rgb.shape[0], int(ys.max()) + 26)
    crop = np.s_[y0:y1, x0:x1]
    visible_depth = depth_m[vehicle]

    fig, axes = plt.subplots(2, 2, figsize=(14, 7.2), constrained_layout=True)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("RGB: Scene01 / 15-deg-left / Camera 0 / frame 0")
    full_depth = np.ma.masked_where((depth_m <= 0) | (depth_m > 80), depth_m)
    full_cmap = plt.colormaps["viridis"].copy()
    full_cmap.set_bad("lightgray")
    depth_plot = axes[0, 1].imshow(full_depth, cmap=full_cmap, vmin=0, vmax=80)
    axes[0, 1].set_title("Depth (meters; >80 m in gray)")
    fig.colorbar(depth_plot, ax=axes[0, 1], shrink=0.72, label="meters")

    axes[1, 0].imshow(rgb[crop])
    axes[1, 0].contour(vehicle[crop], levels=[0.5], colors=["cyan"], linewidths=1)
    axes[1, 0].set_title(f"Zoomed RGB; cyan outline = instance ID {instance_id}")
    near_depth = np.ma.masked_where(~vehicle[crop], depth_m[crop])
    near_cmap = plt.colormaps["plasma"].copy()
    near_cmap.set_bad("lightgray")
    near_plot = axes[1, 1].imshow(
        near_depth,
        cmap=near_cmap,
        vmin=float(np.quantile(visible_depth, 0.01)),
        vmax=float(np.quantile(visible_depth, 0.99)),
    )
    axes[1, 1].set_title("Depth values inside this vehicle mask")
    fig.colorbar(near_plot, ax=axes[1, 1], shrink=0.72, label="meters")
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])

    output = ROOT / "frame0_rgb_depth_instance_visualization.png"
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)
    print(
        f"{output}\ninstance_id={instance_id}, pixels={int(vehicle.sum())}, "
        f"depth_min={visible_depth.min():.2f}m, "
        f"median={np.median(visible_depth):.2f}m, "
        f"max={visible_depth.max():.2f}m"
    )


if __name__ == "__main__":
    main()
