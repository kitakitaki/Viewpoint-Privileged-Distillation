"""RGB-only DA-V2 Base plus two exported, angle-free residual shape networks."""

import argparse
import hashlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from cache_v3_priors import crop, square
from depth_anything_v14 import ROOT, load_depth, infer, write
from train_mean_offset import MeanOffsetNet
from strong_prior_network_v14 import DeployedResidualShapeNet
from train_two_dataset_v3 import centre


def exported(kind, seed):
    path = ROOT / "exports" / f"{kind}_seed{seed}" / "depth_only.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = DeployedResidualShapeNet()
    model.load_state_dict(saved["model"])
    return model.cuda().eval(), dict(
        path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image", default="data/kitti_confirmation_v13/training/image_2/000009.png"
    )
    parser.add_argument("--output", default=str(ROOT / "rgb_only_demo"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mean-mode",
        choices=["preserve_mean", "shared_distance"],
        default="preserve_mean",
    )
    args = parser.parse_args()
    from pathlib import Path

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    backbone = load_depth("vitb")
    prior = infer(backbone, args.image)
    del backbone
    torch.cuda.empty_cache()
    detector = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    image = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).cuda()
    detected = detector([image])[0]
    base, bmeta = exported("studentD", args.seed)
    real, rmeta = exported("aux_real", args.seed)
    distance = None
    if args.mean_mode == "shared_distance":
        distance = MeanOffsetNet().cuda().eval()
        distance.load_state_dict(
            torch.load(
                ROOT / "strong_prior/shared_distance/best.pt",
                map_location="cpu",
                weights_only=True,
            )["model"]
        )
    final = prior.copy()
    union = np.zeros(prior.shape, dtype=bool)
    assigned = np.zeros_like(union)
    vehicles = []
    for i, (label, score) in enumerate(
        zip(detected["labels"].tolist(), detected["scores"].tolist())
    ):
        if label != 3 or score < 0.5:
            continue
        mask = detected["masks"][i, 0].cpu().numpy() >= 0.5
        if mask.sum() < 1000:
            continue
        box = square(detected["boxes"][i].cpu().tolist())
        x = np.concatenate(
            (
                crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                crop(prior, box)[None] / 80,
                crop(mask.astype("uint8"), box, True)[None].astype("float32"),
            ),
            0,
        )
        tensor = torch.from_numpy(x)[None].cuda()
        s0 = base.shape_forward(tensor)
        sr = real.shape_forward(tensor)
        shape = 0.75 * s0 + 0.25 * sr
        residual = (shape - centre(tensor[:, 3] * 80, tensor[:, 4]))[0].cpu().numpy()
        a = distance(tensor).item() if distance is not None else 0.0
        l, t, r, b = box
        patch = np.asarray(
            Image.fromarray(residual).resize((r - l, b - t), Image.Resampling.BILINEAR)
        )
        x0, y0, x1, y1 = (
            max(0, l),
            max(0, t),
            min(r, prior.shape[1]),
            min(b, prior.shape[0]),
        )
        delta = patch[y0 - t : y1 - t, x0 - l : x1 - l].copy()
        inside = mask[y0:y1, x0:x1] & ~assigned[y0:y1, x0:x1]
        if inside.any():
            delta -= delta[inside].mean()
            region = final[y0:y1, x0:x1]
            region[inside] = np.clip(region[inside] + delta[inside] + a, 0.1, 80)
            assigned[y0:y1, x0:x1] |= inside
        union |= mask
        number = len(vehicles) + 1
        np.savez_compressed(
            output / f"vehicle_{number:02d}.npz",
            rgb=crop(rgb, box),
            mask=x[4],
            native_mask=mask.astype(np.uint8),
            prior_depth_m=x[3] * 80,
            student_shape_m=s0[0].cpu().numpy(),
            real_branch_shape_m=sr[0].cpu().numpy(),
            fused_shape_m=shape[0].cpu().numpy(),
            shape_residual_m=residual,
            mean_offset_m=a,
        )
        vehicles.append(
            dict(id=number, class_name="car", score=score, box=box, mean_offset_m=a)
        )
    assert np.array_equal(final[~union], prior[~union])
    np.save(output / "prior_depth_m.npy", prior)
    np.save(output / "final_depth_m.npy", final)
    correction = final - prior
    limit = (
        max(0.01, float(np.percentile(np.abs(correction[union]), 99)))
        if union.any()
        else 0.01
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("RGB")
    for ax, value, title in [
        (axes[0, 1], prior, "DA-V2 metric Base (m)"),
        (axes[1, 0], final, "Refined vehicle depth (m)"),
    ]:
        ax.imshow(value, cmap="magma", vmin=0, vmax=80)
        ax.set_title(title)
    axes[1, 1].imshow(
        np.ma.masked_where(~union, correction), cmap="coolwarm", vmin=-limit, vmax=limit
    )
    axes[1, 1].set_title(f"Vehicle correction (+/-{limit:.2f} m)")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "whole_frame.png", dpi=180)
    plt.close(fig)
    write(
        output / "inference.json",
        dict(
            image=args.image,
            seed=args.seed,
            mean_mode=args.mean_mode,
            vehicles=vehicles,
            shape_checkpoints=[bmeta, rmeta],
            coefficient=0.25,
            input_channels=5,
            ground_truth_read=False,
            angle_network=False,
            angle_input=False,
            camera_intrinsics_input=False,
            background_unchanged=True,
            native_predicted_mask_centering=True,
        ),
    )
    print("RGB_ONLY_DEMO_COMPLETE", len(vehicles), flush=True)


if __name__ == "__main__":
    main()
