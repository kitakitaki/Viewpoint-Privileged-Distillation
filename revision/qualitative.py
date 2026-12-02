"""Make paired illustrations from a deterministic, audited KITTI example."""

import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from revision.common import RUN, DATA, read, write, sha256


def selection(output_root):
    grouped = defaultdict(list)
    for row in read(RUN / "kitti/vehicles.json"):
        grouped[row["frame"]].append(row)
    frame = next(k for k in sorted(grouped) if len(grouped[k]) >= 2 and max(r["mask_pixels"] for r in grouped[k]) >= 10000)
    row = max(grouped[frame], key=lambda r: r["mask_pixels"])
    write(output_root / "qualitative/selection.json", dict(frame=frame, target_object_id=row["object_id"],
        target_mask_pixels=row["mask_pixels"], selection="first numerical frame with at least2 eligible cars and largest predicted mask>=10000; no depth metric used"))
    return row


def plot(row, prior, language, output_root):
    directory = output_root / "qualitative" / prior
    metadata = read(directory / "inference.json")
    rgb = np.array(Image.open(metadata["image"]).convert("RGB"))
    before, after = [np.load(directory / name) for name in ("prior_depth_m.npy", "final_depth_m.npy")]
    with np.load(row["cache"]) as cached:
        mask = cached["native_mask"]
    matches = []
    for vehicle in metadata["vehicles"]:
        with np.load(directory / f"vehicle_{vehicle['id']:02d}.npz") as sample:
            candidate = sample["native_mask"]
        matches.append(np.count_nonzero(mask & candidate) / max(1, np.count_nonzero(mask | candidate)))
    assert max(matches) > .999
    l, t, r, b = row["box"]
    l, t, r, b = max(0, l), max(0, t), min(rgb.shape[1], r), min(rgb.shape[0], b)
    cut = np.s_[t:b, l:r]
    low, high = np.percentile(np.r_[before[mask], after[mask]], (2, 98))
    zh = language == "zh"
    plt.rcParams.update({"font.family": "SimSun" if zh else "Times New Roman",
                         "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.unicode_minus": False})
    fig = plt.figure(figsize=(88/25.4, 60/25.4), facecolor="white")
    w = .308
    h = w * 88/60 * rgb.shape[0]/rgb.shape[1]
    top = [fig.add_axes([x, .79, w, h]) for x in (.015, .346, .677)]
    w = .445
    h = min(.62, w * 88/60 * (b-t)/(r-l))
    bottom = [fig.add_axes([x, .06, w, h]) for x in (.025, .53)]
    labels = ["RGB", "先验深度", "细化深度"] if zh else ["RGB", "Prior depth", "Refined depth"]
    top[0].imshow(rgb)
    for ax, value in zip(top[1:], (before, after)):
        ax.imshow(value, cmap="magma", vmin=0, vmax=80)
    yy, xx = np.nonzero(mask)
    for ax, label in zip(top, labels):
        ax.text(.5, 1.07, label, transform=ax.transAxes, ha="center", va="bottom")
    for ax in top[1:]:
        ax.add_patch(Rectangle((xx.min(), yy.min()), xx.max()-xx.min(), yy.max()-yy.min(),
                               fill=False, edgecolor="#00B8C4", linewidth=.8))
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#ededed")
    for ax, value in zip(bottom, (before, after)):
        ax.imshow(np.ma.masked_where(~mask[cut], value[cut]), cmap=cmap, vmin=low, vmax=high)
    for ax in top + bottom:
        ax.set_axis_off()
    for source, target, target_x in zip(top[1:], bottom, (.82, .18)):
        start = fig.transFigure.inverted().transform(source.transData.transform((float(xx.mean()), float(yy.max()))))
        end = fig.transFigure.inverted().transform(target.transAxes.transform((target_x, 1)))
        fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure, arrowstyle="-|>",
                                      mutation_scale=6, color="#009CA7", linewidth=.7))
    folder = Path("manuscript/chinese/figures" if zh else "manuscript/figures")
    folder.mkdir(parents=True, exist_ok=True)
    name = "resnet18" if prior == "weak" else "da"
    for suffix in ("pdf", "png", "svg"):
        fig.savefig(folder / f"qualitative_{name}_{language}.{suffix}", bbox_inches="tight", pad_inches=.015,
                    **({"dpi": 300} if suffix == "png" else {}))
    plt.close(fig)
    return dict(prior=prior, language=language, frame=row["frame"],
                object_id=row["object_id"], depth_color_range_m=[float(low), float(high)],
                target_mask_pixels=int(mask.sum()), source_checkpoint_hashes=metadata["checkpoints"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/residual_v17"))
    parser.add_argument("--refiner-root", type=Path)
    parser.add_argument("--study-root", type=Path)
    parser.add_argument("--fusion-selection", type=Path)
    args = parser.parse_args()
    row = selection(args.run_root)
    image = (DATA / f"kitti/training/image_2/{row['frame']}.png").resolve()
    figures = []
    weights = ({p:v["selected"]["weight_real"] for p,v in
                read(args.fusion_selection)["results"].items()} if args.fusion_selection else dict(weak=.25, da=.25))
    for prior in ("weak", "da"):
        directory = args.run_root / "qualitative" / prior
        if not (directory / "inference.json").exists():
            command = [sys.executable, "-m", "reproduction.predict", "--prior",
                "resnet18" if prior == "weak" else "da", "--image", str(image),
                "--output", str(directory.resolve()), "--fusion-weight", str(weights[prior])]
            if args.refiner_root is not None:
                refiner = args.refiner_root if prior == "weak" else Path("runs/depth_anything_v14/strong_prior")
                command += ["--refiner-root", str(refiner)]
            if args.study_root is not None:
                command += ["--study-root", str(args.study_root)]
            subprocess.run(command, check=True)
        metadata = read(directory / "inference.json")
        metadata["image"] = image.relative_to(Path.cwd()).as_posix()
        write(directory / "inference.json", metadata)
        for language in ("en", "zh"):
            figures.append(plot(row, prior, language, args.run_root))
    write(args.run_root / "qualitative/figures.json", dict(figures=figures, source_sha256=sha256(__file__)))


if __name__ == "__main__":
    main()
