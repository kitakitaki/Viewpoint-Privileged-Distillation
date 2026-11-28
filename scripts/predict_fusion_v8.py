"""RGB-only full-image demo with all intermediate shape contributions saved."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from cache_v3_priors import crop, square
from evaluate_two_dataset_v3 import paste
from fusion_student_v8 import FusedStudent, ROOT
from train_depth_baseline import DepthNet
from train_mean_offset import MeanOffsetNet
from train_two_dataset_v3 import centre


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--image",
        default="data/vkitti2_selected/Scene18/clone/frames/rgb/Camera_0/rgb_00097.jpg",
    )
    p.add_argument("--output", type=Path, default=ROOT / "rgb_only_demo")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    torch.backends.cudnn.allow_tf32 = False
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    image = torch.from_numpy(rgb.astype("float32").transpose(2, 0, 1) / 255).to(
        args.device
    )
    backbone = DepthNet().to(args.device).eval()
    backbone.load_state_dict(
        torch.load(
            "runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False
        )["model"]
    )
    small = backbone(
        F.interpolate(
            image[None], size=(192, 640), mode="bilinear", align_corners=False
        )
    )
    prior = (
        F.interpolate(small, size=rgb.shape[:2], mode="bilinear", align_corners=False)[
            0, 0
        ]
        .cpu()
        .numpy()
    )
    detector = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .to(args.device)
        .eval()
    )
    detection = detector([image])[0]
    distance = MeanOffsetNet().to(args.device).eval()
    distance.load_state_dict(
        torch.load(
            "runs/mean_offset_v1/best.pt", map_location="cpu", weights_only=False
        )["model"]
    )
    fusion = FusedStudent(42, "real").to(args.device).eval()
    outputs = {name: prior.copy() for name in ("original", "real_fused")}
    assigned = {name: np.zeros(rgb.shape[:2], dtype=bool) for name in outputs}
    mask_union = np.zeros(rgb.shape[:2], dtype=bool)
    vehicles = []
    for i, (label, score) in enumerate(
        zip(detection["labels"].tolist(), detection["scores"].tolist())
    ):
        mask = detection["masks"][i, 0].cpu().numpy() >= 0.5
        if label not in (3, 6, 8) or score < 0.5 or mask.sum() < 1000:
            continue
        box = square(detection["boxes"][i].cpu().tolist())
        rgb_crop = crop(rgb, box).astype("float32") / 255
        prior_crop = crop(prior, box)
        mask_crop = crop(mask.astype("uint8"), box, True).astype("float32")
        raw = torch.from_numpy(
            np.concatenate(
                (rgb_crop.transpose(2, 0, 1), prior_crop[None], mask_crop[None]), 0
            )
        )[None].to(args.device)
        x = raw.clone()
        x[:, 3] /= 80
        offset = distance(x)
        original = fusion.base(x)
        real = fusion.extra(x)
        combined = 0.75 * original + 0.25 * real
        deltas = {
            name: (shape - centre(raw[:, 3], raw[:, 4]) + offset[:, None, None])
            * raw[:, 4]
            for name, shape in (("original", original), ("real_fused", combined))
        }
        for name, delta in deltas.items():
            paste(
                outputs[name],
                dict(row=dict(box=box), x=raw[0].cpu(), delta=delta[0].cpu()),
                1.0,
                assigned[name],
            )
        mask_union |= mask
        number = len(vehicles) + 1
        np.savez_compressed(
            out / f"vehicle_{number:02d}.npz",
            rgb=rgb_crop,
            mask=mask_crop,
            prior_depth_m=prior_crop,
            original_shape_m=original[0].cpu().numpy(),
            real_branch_shape_m=real[0].cpu().numpy(),
            fused_shape_m=combined[0].cpu().numpy(),
            weighted_real_contribution_m=(0.25 * (real - original))[0].cpu().numpy(),
            mean_offset_m=offset.item(),
        )
        vehicles.append(
            dict(
                id=number,
                label=label,
                class_name={3: "car", 6: "bus", 8: "truck"}[label],
                detection_score=score,
                box=box,
                mean_offset_m=offset.item(),
            )
        )
    np.save(out / "prior_depth_m.npy", prior)
    for name, array in outputs.items():
        array[~mask_union] = prior[~mask_union]
        assert np.array_equal(array[~assigned[name]], prior[~assigned[name]])
        assert np.array_equal(array[~mask_union], prior[~mask_union])
        np.save(out / f"depth_{name}_m.npy", array)
    metadata = dict(
        image=args.image,
        source="real",
        seed=42,
        vehicles=vehicles,
        coefficient=0.25,
        angle_input=False,
        angle_network=False,
        camera_intrinsics_input=False,
        ground_truth_read=False,
        input_channels=5,
        shape_networks=2,
        device=args.device,
        background_unchanged=True,
        selection="seed-42 validation demo; independent confirmation pending",
    )
    (out / "inference.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overlay = rgb.astype(float) / 255
    overlay[mask_union] = 0.55 * overlay[mask_union] + 0.45 * np.array([0.1, 0.8, 0.9])
    panels = [
        ("RGB", rgb),
        ("Detected vehicle masks", overlay),
        ("Prior depth (m)", prior),
        ("Original student (m)", outputs["original"]),
        ("Real-data fusion (m)", outputs["real_fused"]),
        ("Added depth correction (m)", outputs["real_fused"] - outputs["original"]),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(14, 8))
    limit = (
        max(float(np.quantile(np.abs(panels[-1][1][mask_union]), 0.98)), 0.01)
        if mask_union.any()
        else 0.01
    )
    for ax, (title, array) in zip(axes.flat, panels):
        options = (
            {}
            if array.ndim == 3
            else (
                dict(cmap="coolwarm", vmin=-limit, vmax=limit)
                if title.startswith("Added")
                else dict(cmap="magma", vmin=0, vmax=80)
            )
        )
        plotted = ax.imshow(array, **options)
        if array.ndim == 2:
            fig.colorbar(plotted, ax=ax, fraction=0.025, pad=0.02)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "whole_frame.png", dpi=160)
    print(
        json.dumps(
            dict(
                output=str(out),
                vehicles=len(vehicles),
                ground_truth_read=False,
                background_unchanged=True,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
