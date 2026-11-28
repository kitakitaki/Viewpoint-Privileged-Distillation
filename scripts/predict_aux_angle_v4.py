"""RGB-only inference comparing the four v4 training strategies.

All deployed refiners have their angle heads physically removed. Ground-truth
files are read only by the optional plotting routine, after inference finishes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from train_aux_angle_v4 import RUN, AuxShapeNet
from train_depth_baseline import DepthNet
from train_mean_offset import MeanOffsetNet
from train_two_dataset_v3 import centre
from cache_v3_priors import crop, square
from evaluate_two_dataset_v3 import paste


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        default="data/vkitti2_selected/Scene20/clone/frames/rgb/Camera_0/rgb_00000.jpg",
    )
    parser.add_argument("--output", default=str(RUN / "rgb_only_demo"))
    parser.add_argument("--plot-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    raw = torch.from_numpy(rgb.astype("float32").transpose(2, 0, 1) / 255).cuda()
    depth = DepthNet().cuda().eval()
    depth.load_state_dict(
        torch.load(
            "runs/depth_baseline_v1/best.pt", map_location="cuda", weights_only=False
        )["model"]
    )
    prior = depth(
        F.interpolate(raw[None], size=(192, 640), mode="bilinear", align_corners=False)
    )
    prior = (
        F.interpolate(prior, size=rgb.shape[:2], mode="bilinear", align_corners=False)[
            0, 0
        ]
        .cpu()
        .numpy()
    )
    segment = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    detection = segment([raw])[0]
    mean_model = MeanOffsetNet().cuda().eval()
    mean_model.load_state_dict(
        torch.load(
            "runs/mean_offset_v1/best.pt", map_location="cuda", weights_only=False
        )["model"]
    )
    selection = json.loads((RUN / "selection.json").read_text())
    models = {}
    for mode, strength in [
        ("B", 0.0),
        ("G", 0.1),
        ("S", selection["spatial_strength"]),
        ("P", selection["spatial_strength"]),
    ]:
        model = AuxShapeNet().cuda().eval()
        model.global_angle = nn.Identity()
        model.spatial_angle = nn.Identity()
        checkpoint = torch.load(
            RUN / f"{mode}_l{strength:g}_seed42/depth_only.pt",
            map_location="cuda",
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model"])
        assert not any("angle" in name for name in model.state_dict())
        models[mode] = model
    final = {mode: prior.copy() for mode in models}
    assigned = {mode: np.zeros(rgb.shape[:2], dtype=bool) for mode in models}
    vehicles = []
    crops = []
    for j, (label, score) in enumerate(
        zip(detection["labels"].tolist(), detection["scores"].tolist())
    ):
        mask = detection["masks"][j, 0].cpu().numpy() >= 0.5
        if label not in (3, 6, 8) or score < 0.5 or mask.sum() < 1000:
            continue
        box = square(detection["boxes"][j].cpu().tolist())
        rgbc = crop(rgb, box).astype("float32") / 255
        dc = crop(prior, box)
        mc = crop(mask.astype("uint8"), box, True).astype("float32")
        x = torch.from_numpy(
            np.concatenate((rgbc.transpose(2, 0, 1), dc[None], mc[None]), 0)
        )[None].cuda()
        normalized = x.clone()
        normalized[:, 3] /= 80
        offset = mean_model(normalized)
        item = dict(rgb=rgbc, mask=mc, prior_depth_m=dc, mean_offset_m=offset.item())
        for mode, model in models.items():
            shape = model(x)
            correction = (shape - centre(x[:, 3], x[:, 4]) + offset[:, None, None]) * x[
                :, 4
            ]
            paste(
                final[mode],
                dict(row=dict(box=box), x=x[0].cpu(), delta=correction[0].cpu()),
                1.0,
                assigned[mode],
            )
            item[f"shape_{mode}_m"] = shape[0].cpu().numpy()
        vehicle_id = len(vehicles) + 1
        vehicles.append(
            dict(
                id=vehicle_id,
                box=box,
                label=label,
                score=score,
                mean_offset_m=offset.item(),
            )
        )
        np.savez_compressed(out / f"vehicle_{vehicle_id:02d}.npz", **item)
        crops.append(item)
    np.save(out / "prior_depth_m.npy", prior)
    for mode in models:
        assert np.array_equal(final[mode][~assigned[mode]], prior[~assigned[mode]])
        np.save(out / f"depth_{mode}_m.npy", final[mode])
    (out / "inference.json").write_text(
        json.dumps(
            dict(
                image=args.image,
                vehicles=vehicles,
                angle_heads_present=False,
                angle_labels_used=False,
                gt_used_for_inference=False,
                gate_used=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    panels = [("RGB", rgb), ("Prior depth", prior)] + [
        (mode, final[mode]) for mode in models
    ]
    for ax, (title, array) in zip(axes.flat, panels):
        ax.imshow(
            array, **({} if title == "RGB" else dict(cmap="magma", vmin=0, vmax=80))
        )
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "whole_frame.png", dpi=150)
    if args.plot_reference:
        reference_path = (
            Path(args.image).parent.parent.parent
            / "depth"
            / "Camera_0"
            / f"depth_{Path(args.image).stem.split('_')[-1]}.png"
        )
        truth = np.asarray(Image.open(reference_path), dtype="float32") / 100
        fig, axes = plt.subplots(len(crops), 7, figsize=(17, 3 * len(crops)))
        errors = []
        for i, (item, vehicle) in enumerate(zip(crops, vehicles)):
            m = item["mask"] > 0.5
            z = crop(truth, vehicle["box"], True)
            valid = m & (z > 0.1) & (z <= 80)
            ref_shape = z - z[valid].mean()
            prior_shape = item["prior_depth_m"] - item["prior_depth_m"][valid].mean()
            shapes = [prior_shape] + [
                item[f"shape_{mode}_m"] - item[f"shape_{mode}_m"][valid].mean()
                for mode in models
            ]
            errors.append(
                dict(
                    id=i + 1,
                    **{
                        name: float(np.abs(value[valid] - ref_shape[valid]).mean())
                        for name, value in zip(["A"] + list(models), shapes)
                    },
                )
            )
            for col, (ax, array) in enumerate(
                zip(axes[i], [item["rgb"], ref_shape] + shapes)
            ):
                if col == 0:
                    ax.imshow(array)
                else:
                    ax.imshow(
                        np.ma.masked_where(~valid, array),
                        cmap="coolwarm",
                        vmin=-3,
                        vmax=3,
                    )
                ax.set_title(
                    ([f"#{i+1} RGB", "GT shape", "Prior shape"] + list(models))[col],
                    fontsize=10,
                )
                ax.axis("off")
        fig.suptitle(
            "Visible depth shape: same scale +/-3 m; reference is used only for plotting",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / "vehicle_shapes_with_reference.png", dpi=160)
        (out / "plot_reference_scores.json").write_text(
            json.dumps(errors, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            dict(output=str(out), vehicles=len(vehicles), angle_heads_present=False)
        )
    )


if __name__ == "__main__":
    main()
