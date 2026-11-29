"""Export compact, single-column prior/refinement examples for both papers."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image


MM = 1 / 25.4
DEPTH_CMAP = "magma"


def visible_crop(array, box):
    left, top, right, bottom = box
    height, width = array.shape[:2]
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    return array[top:bottom, left:right]


def panel_letter(ax, letter):
    ax.text(
        0.025,
        0.95,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        color="white",
        bbox={"facecolor": "black", "alpha": 0.62, "edgecolor": "none", "pad": 1.5},
    )


def draw_figure(run_dir, output, language):
    run_dir = Path(run_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((run_dir / "inference.json").read_text(encoding="utf-8"))
    vehicle = metadata["vehicles"][0]
    box = tuple(round(value) for value in vehicle["box"])
    data = np.load(run_dir / "vehicle_01.npz")
    rgb = np.asarray(Image.open(metadata["image"]).convert("RGB"))
    prior = np.load(run_dir / "prior_depth_m.npy")
    refined = np.load(run_dir / "final_depth_m.npy")
    mask = data["native_mask"].astype(bool)
    ys, xs = np.where(mask)

    rgb_crop = visible_crop(rgb, box)
    prior_crop = visible_crop(prior, box)
    refined_crop = visible_crop(refined, box)
    mask_crop = visible_crop(mask, box)
    local_low, local_high = np.percentile(
        np.concatenate((prior[mask], refined[mask])), [2, 98]
    )

    if language == "zh":
        font = "SimSun"
        stem = "qualitative_depth_v14_zh"
    else:
        font = "Times New Roman"
        stem = "qualitative_depth_v14_en"

    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(88 * MM, 76 * MM), facecolor="white")

    # Three full-scene views fit across one conference-paper column.
    scene_x = [0.03, 0.355, 0.68]
    scene_w = 0.29
    scene_h = scene_w * (88 / 76) / (rgb.shape[1] / rgb.shape[0])
    scene_y = 0.84
    scene_axes = [fig.add_axes([x, scene_y, scene_w, scene_h]) for x in scene_x]

    # The two enlarged depth crops occupy the lower half of the column.
    crop_x = [0.03, 0.515]
    crop_w = 0.455
    crop_aspect = rgb_crop.shape[1] / rgb_crop.shape[0]
    crop_h = crop_w * (88 / 76) / crop_aspect
    crop_y = 0.12
    crop_axes = [fig.add_axes([x, crop_y, crop_w, crop_h]) for x in crop_x]

    scene_axes[0].imshow(rgb)
    scene_axes[1].imshow(prior, cmap=DEPTH_CMAP, vmin=0, vmax=80, interpolation="nearest")
    scene_axes[2].imshow(refined, cmap=DEPTH_CMAP, vmin=0, vmax=80, interpolation="nearest")

    x0, x1 = xs.min() / rgb.shape[1], (xs.max() + 1) / rgb.shape[1]
    y0, y1 = 1 - (ys.max() + 1) / rgb.shape[0], 1 - ys.min() / rgb.shape[0]
    # Box the target in both depth panels so each crop has an explicit source.
    for ax in scene_axes[1:]:
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                transform=ax.transAxes,
                fill=False,
                edgecolor="#00D8E6",
                linewidth=1.0,
            )
        )

    depth_map = plt.get_cmap(DEPTH_CMAP).copy()
    depth_map.set_bad("#e5e5e5")
    crop_axes[0].imshow(
        np.ma.masked_where(~mask_crop, prior_crop),
        cmap=depth_map,
        vmin=local_low,
        vmax=local_high,
        interpolation="nearest",
    )
    crop_axes[0].contour(mask_crop, levels=[0.5], colors=["#00D8E6"], linewidths=0.7)
    crop_axes[1].imshow(
        np.ma.masked_where(~mask_crop, refined_crop),
        cmap=depth_map,
        vmin=local_low,
        vmax=local_high,
        interpolation="nearest",
    )
    crop_axes[1].contour(mask_crop, levels=[0.5], colors=["#00D8E6"], linewidths=0.7)

    for letter, ax in zip("abcef", scene_axes + crop_axes):
        ax.set_axis_off()
        panel_letter(ax, letter)

    # Link prior b to crop e and refined output c to crop f.
    callouts = [
        (scene_axes[1], ((x0 + x1) / 2, y0), crop_axes[0], (0.88, 1.0)),
        (scene_axes[2], ((x0 + x1) / 2, y0), crop_axes[1], (0.12, 1.0)),
    ]
    for source_ax, source_xy, target_ax, target_xy in callouts:
        start = fig.transFigure.inverted().transform(
            source_ax.transAxes.transform(source_xy)
        )
        target = fig.transFigure.inverted().transform(
            target_ax.transAxes.transform(target_xy)
        )
        fig.add_artist(
            FancyArrowPatch(
                start,
                target,
                transform=fig.transFigure,
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.0",
                mutation_scale=7,
                linewidth=0.8,
                color="#00AEBB",
                zorder=10,
            )
        )

    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 300})):
        fig.savefig(
            output.with_name(f"{stem}.{suffix}"),
            bbox_inches="tight",
            pad_inches=0.02,
            **kwargs,
        )
    plt.close(fig)
    return {
        "frame": Path(metadata["image"]).stem,
        "largest_predicted_mask_pixels": int(mask.sum()),
        "crop_depth_percentile_range_m": [float(local_low), float(local_high)],
        "full_scene_panels": ["rgb", "prior depth", "refined depth"],
        "zoom_panels": ["prior vehicle crop", "refined vehicle crop"],
        "depth_colorbars": False,
        "background_unchanged": metadata["background_unchanged"],
        "angle_network_used": metadata["angle_network"],
        "outputs": [str(output.with_name(f"{stem}.{suffix}")) for suffix in ("pdf", "svg", "png")],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir", default="runs/depth_anything_v14/qualitative/000321"
    )
    parser.add_argument("--english-dir", default="manuscript/figures")
    parser.add_argument("--chinese-dir", default="manuscript/chinese/figures")
    args = parser.parse_args()
    results = [
        draw_figure(args.run_dir, Path(args.english_dir) / "qualitative_depth_v14_en.pdf", "en"),
        draw_figure(args.run_dir, Path(args.chinese_dir) / "qualitative_depth_v14_zh.pdf", "zh"),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
