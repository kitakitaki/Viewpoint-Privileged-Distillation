"""Make matched KITTI illustrations for the two frozen depth priors."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image
import torch

from cache_v3_priors import crop
from consolidate_paper_experiments import local_mask, native_residual
from depth_anything_v14 import read, write
from fusion_student_v12 import load_student
from train_two_dataset_v3 import centre

OUT = Path("runs/paper_consolidation/qualitative")
STRONG = Path("runs/depth_anything_v14/qualitative/000321")


@torch.no_grad()
def weak_demo():
    metadata = read(STRONG / "inference.json")
    image = metadata["image"]
    prior = np.load("data/depth_anything_v14/kitti/current/000321.npy")
    rgb = np.asarray(Image.open(image).convert("RGB"))
    model = load_student(42, "real").cuda().eval()
    final = prior.copy()
    assigned = np.zeros(prior.shape, dtype=bool)
    for vehicle in metadata["vehicles"]:
        box = vehicle["box"]
        with np.load(STRONG / f"vehicle_{vehicle['id']:02d}.npz") as sample:
            mask = sample["native_mask"].astype(bool)
        x = np.concatenate((crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                            crop(prior, box)[None] / 80,
                            crop(mask.astype("uint8"), box, True)[None].astype("float32")), 0)
        tensor = torch.from_numpy(x)[None].cuda()
        shape = model(tensor)[0].cpu().numpy()
        coarse = centre(tensor[:, 3] * 80, tensor[:, 4])[0].cpu().numpy()
        delta = native_residual(shape, coarse, box, local_mask(mask, box))
        l, t, r, b = box
        x0, y0, x1, y1 = max(l, 0), max(t, 0), min(r, prior.shape[1]), min(b, prior.shape[0])
        inside = mask[y0:y1, x0:x1] & ~assigned[y0:y1, x0:x1]
        correction = delta[y0-t:y1-t, x0-l:x1-l]
        final[y0:y1, x0:x1][inside] = np.clip(
            prior[y0:y1, x0:x1][inside] + correction[inside], .1, 80)
        assigned[y0:y1, x0:x1] |= inside
    assert np.array_equal(prior[~assigned], final[~assigned])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "resnet18_prior_depth_m.npy", prior)
    np.save(OUT / "resnet18_final_depth_m.npy", final)
    write(OUT / "inference.json", dict(
        image=image, frame="000321", seed=42, masks="same native Mask R-CNN masks as DA example",
        mean_mode="preserve_mean", angle_input=False, angle_network=False,
        ground_truth_read=False, coefficient=.25, background_unchanged=True,
        weak_checkpoint="runs/reprojected_real_v12/frozen_fusion/real_seed42/depth_only.pt",
        strong_source=str(STRONG / "inference.json")
    ))


def plot(prior, final, name, language):
    metadata = read(STRONG / "inference.json")
    rgb = np.asarray(Image.open(metadata["image"]).convert("RGB"))
    with np.load(STRONG / "vehicle_01.npz") as sample:
        mask = sample["native_mask"].astype(bool)
    l, t, r, b = metadata["vehicles"][0]["box"]
    l, t, r, b = max(l, 0), max(t, 0), min(r, rgb.shape[1]), min(b, rgb.shape[0])
    cut = np.s_[t:b, l:r]
    local = mask[cut]
    low, high = np.percentile(np.r_[prior[mask], final[mask]], (2, 98))
    zh = language == "zh"
    plt.rcParams.update({"font.family": "SimSun" if zh else "Times New Roman",
                         "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.unicode_minus": False})
    fig = plt.figure(figsize=(88/25.4, 60/25.4), facecolor="white")
    top_w = .308
    top_h = top_w * (88/60) * rgb.shape[0]/rgb.shape[1]
    top = [fig.add_axes([x, .79, top_w, top_h]) for x in (.015, .346, .677)]
    bottom_w = .445
    bottom_h = bottom_w * (88/60) * (b-t)/(r-l)
    bottom = [fig.add_axes([x, .06, bottom_w, bottom_h]) for x in (.025, .53)]
    labels = ["RGB", "先验深度", "细化深度"] if zh else ["RGB", "Prior depth", "Refined depth"]
    top[0].imshow(rgb)
    top[1].imshow(prior, cmap="magma", vmin=0, vmax=80)
    top[2].imshow(final, cmap="magma", vmin=0, vmax=80)
    for ax, label in zip(top, labels):
        ax.text(.5, 1.07, label, transform=ax.transAxes, ha="center", va="bottom")
    yy, xx = np.where(mask)
    box = (xx.min(), yy.min(), xx.max()-xx.min(), yy.max()-yy.min())
    for ax in top[1:]:
        ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False,
                               edgecolor="#00B8C4", linewidth=.8))
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#ededed")
    for ax, array in zip(bottom, (prior, final)):
        ax.imshow(np.ma.masked_where(~local, array[cut]), cmap=cmap,
                  vmin=low, vmax=high, interpolation="nearest")
        ax.contour(local, levels=[.5], colors=["#00B8C4"], linewidths=.6)
    for ax in top + bottom:
        ax.set_axis_off()
    for source, dest, target_x in zip(top[1:], bottom, (.82, .18)):
        start = fig.transFigure.inverted().transform(
            source.transData.transform((float(xx.mean()), float(yy.max()))))
        end = fig.transFigure.inverted().transform(dest.transAxes.transform((target_x, 1)))
        fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure,
                                      arrowstyle="-|>", mutation_scale=6,
                                      color="#009CA7", linewidth=.7))
    folder = Path("manuscript/chinese/figures" if zh else "manuscript/figures")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"qualitative_{name}_{language}"
    for suffix, kwargs in (("pdf", {}), ("svg", {}), ("png", {"dpi": 300})):
        fig.savefig(folder / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=.015, **kwargs)
    plt.close(fig)
    return dict(model=name, language=language, frame="000321",
                crop_range_m=[float(low), float(high)], labels=labels,
                panel_letters=False, colorbar=False, native_mask_pixels=int(mask.sum()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    weak_demo()
    weak_prior = np.load(OUT / "resnet18_prior_depth_m.npy")
    weak_final = np.load(OUT / "resnet18_final_depth_m.npy")
    strong_prior = np.load(STRONG / "prior_depth_m.npy")
    strong_final = np.load(STRONG / "final_depth_m.npy")
    figures = [
        plot(prior, final, name, language)
        for name, prior, final in (("resnet18", weak_prior, weak_final), ("da", strong_prior, strong_final))
        for language in ("zh", "en")
    ]
    write(OUT / "figures.json", dict(figures=figures,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(json.dumps(figures, ensure_ascii=False, indent=2))
