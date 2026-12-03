"""RGB-only inference for both paper priors, with native-mask mean preservation."""

import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path("scripts").resolve()))
sys.path.insert(0, str(Path.cwd()))

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights

from cache_v3_priors import crop, square
from depth_anything_v14 import load_depth
from strong_prior_network_v14 import DeployedResidualShapeNet
from predict_angle_student_v5 import DeployedStudent
from train_depth_baseline import DepthNet
from train_two_dataset_v3 import centre
from reproduction.workspace import write
from reproduction.weights import release_weights, sha256


def residual_student(kind, seed, device, root=None):
    if root is None:
        exported = Path(f"runs/depth_anything_v14/exports/{kind}_seed{seed}/depth_only.pt")
        checkpoint = exported if exported.exists() else Path(
            f"runs/depth_anything_v14/strong_prior/{kind}_seed{seed}/best.pt")
    else:
        checkpoint = root / f"{kind}_seed{seed}/best.pt"
    state = dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    state["e0.0.weight"] = state["e0.0.weight"][:, :5].contiguous()
    model = DeployedResidualShapeNet()
    model.load_state_dict(state)
    return model.to(device).eval(), checkpoint


def shape_student(prior, kind, seed, device, study, checkpoint=None):
    released = checkpoint is not None
    if released:
        checkpoint = Path(checkpoint)
    elif prior == "resnet18":
        checkpoint = (Path(f"runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt")
            if kind == "studentD" else Path(f"runs/reprojected_real_v12/rays_real_l0.1_base0.0003_seed{seed}_kdD_norays_initB_view0.05/best.pt"))
    elif kind == "studentD":
        checkpoint = study / f"da/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt"
    else:
        import json
        index = json.loads((study / "auxiliary_index.json").read_text(encoding="utf-8"))
        checkpoint = Path(index[str(seed)]["real"])
    state = dict(torch.load(checkpoint, map_location="cpu", weights_only=released)["model"])
    state["e0.0.weight"] = state["e0.0.weight"][:, :5].contiguous()
    model = DeployedStudent()
    model.load_state_dict(state)
    return model.to(device).eval(), checkpoint


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", choices=["resnet18", "da"], required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--weights", type=Path,
                        help="Extracted Release bundle containing manifest.json")
    parser.add_argument("--refiner-root", type=Path,
                        help="Directory containing the selected residual student checkpoints")
    parser.add_argument("--study-root", type=Path,
                        help="Directory containing the direct-shape study and auxiliary index")
    parser.add_argument("--fusion-weight", type=float,
                        help="Real-adapted student weight; default: current paper setting")
    args = parser.parse_args()
    bundle, released = release_weights(args.weights, args.prior, args.seed) if args.weights else (None, {})
    if args.fusion_weight is None:
        current = Path("runs/selected_fusion_v20/paper_tables.json")
        if bundle:
            args.fusion_weight = bundle["fusion_weight_real"]
        elif current.exists() and args.refiner_root is None:
            import json
            settings = json.loads(current.read_text(encoding="utf-8"))
            args.fusion_weight = settings["fusion_weights_real"]["weak" if args.prior == "resnet18" else "da"]
        else:
            args.fusion_weight = .25
    if not 0 <= args.fusion_weight <= 1:
        parser.error("--fusion-weight must be between 0 and 1")
    study = args.study_root or Path("runs/direct_v18")
    direct_shape = args.weights is not None or args.study_root is not None or (
        args.refiner_root is None and (study / "paper_tables.json").exists())
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    image = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).to(args.device)
    checkpoints = []
    if args.prior == "resnet18":
        checkpoint = released.get("depth_prior", Path("runs/depth_baseline_v1/best.pt"))
        depth = DepthNet(pretrained=False).to(args.device).eval()
        depth.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=bool(bundle))["model"])
        prior = F.interpolate(depth(F.interpolate(image[None], size=(192, 640),
                    mode="bilinear", align_corners=False)), size=rgb.shape[:2],
                    mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        if direct_shape:
            base_model, base_path = shape_student(args.prior, "studentD", args.seed, args.device, study, released.get("student"))
            real_model, real_path = shape_student(args.prior, "aux_real", args.seed, args.device, study, released.get("real"))
        else:
            refiner_root = args.refiner_root or Path("runs/residual_v17/weak")
            base_model, base_path = residual_student("studentD", args.seed, args.device, refiner_root)
            real_model, real_path = residual_student("aux_real", args.seed, args.device, refiner_root)
        base, real = base_model.shape_forward, real_model.shape_forward
        checkpoints += [checkpoint, base_path, real_path]
    else:
        if bundle:
            from setup_depth_anything_v14 import download, CHECKSUMS, WEIGHTS
            official = WEIGHTS / "depth_anything_v2_metric_vkitti_vitb.pth"
            download(bundle["external_prior"]["url"], official)
            if sha256(official) != CHECKSUMS["vitb"]:
                raise ValueError(f"Official DA checkpoint checksum mismatch: {official}")
        depth = load_depth("vitb", device=args.device)
        tensor, shape = depth.image2tensor(np.ascontiguousarray(rgb[:, :, ::-1]), 518)
        predicted = depth(tensor.to(args.device))
        prior = F.interpolate(predicted[:, None], shape, mode="bilinear",
                              align_corners=True)[0, 0].cpu().numpy()
        if direct_shape:
            base_model, base_path = shape_student(args.prior, "studentD", args.seed, args.device, study, released.get("student"))
            real_model, real_path = shape_student(args.prior, "aux_real", args.seed, args.device, study, released.get("real"))
        else:
            base_model, base_path = residual_student("studentD", args.seed, args.device, args.refiner_root)
            real_model, real_path = residual_student("aux_real", args.seed, args.device, args.refiner_root)
        base, real = base_model.shape_forward, real_model.shape_forward
        checkpoints += [Path("data/pretrained/depth_anything_v2/depth_anything_v2_metric_vkitti_vitb.pth"),
                        base_path, real_path]
    del depth
    detector = maskrcnn_resnet50_fpn(
        weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT).to(args.device).eval()
    detected = detector([image])[0]
    args.output.mkdir(parents=True, exist_ok=True)
    final = prior.copy()
    assigned = np.zeros(prior.shape, dtype=bool)
    vehicles = []
    for index, (label, score) in enumerate(zip(detected["labels"].tolist(), detected["scores"].tolist())):
        if label != 3 or score < .5:
            continue
        mask = detected["masks"][index, 0].cpu().numpy() >= .5
        if mask.sum() < 1000:
            continue
        box = square(detected["boxes"][index].cpu().tolist())
        x = np.concatenate((crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                            crop(prior, box)[None] / 80,
                            crop(mask.astype("uint8"), box, True)[None].astype("float32")), 0)
        tensor = torch.from_numpy(x)[None].to(args.device)
        s0, sr = base(tensor), real(tensor)
        shape = (1-args.fusion_weight) * s0 + args.fusion_weight * sr
        residual = (shape - centre(tensor[:, 3] * 80, tensor[:, 4]))[0].cpu().numpy()
        l, t, r, b = box
        patch = np.asarray(Image.fromarray(residual).resize(
            (r-l, b-t), Image.Resampling.BILINEAR))
        x0, y0, x1, y1 = max(l, 0), max(t, 0), min(r, prior.shape[1]), min(b, prior.shape[0])
        inside = mask[y0:y1, x0:x1] & ~assigned[y0:y1, x0:x1]
        delta = patch[y0-t:y1-t, x0-l:x1-l].copy()
        if inside.any():
            delta -= delta[inside].mean()
            final[y0:y1, x0:x1][inside] = np.clip(
                prior[y0:y1, x0:x1][inside] + delta[inside], .1, 80)
            assigned[y0:y1, x0:x1] |= inside
        number = len(vehicles) + 1
        np.savez_compressed(args.output / f"vehicle_{number:02d}.npz",
            rgb=crop(rgb, box), mask=x[4], native_mask=mask,
            prior_depth_m=x[3]*80, student_shape_m=s0[0].cpu().numpy(),
            real_branch_shape_m=sr[0].cpu().numpy(),
            fused_shape_m=shape[0].cpu().numpy(), residual_m=residual)
        vehicles.append(dict(id=number, score=score, box=box))
    assert np.array_equal(final[~assigned], prior[~assigned])
    np.save(args.output / "prior_depth_m.npy", prior)
    np.save(args.output / "final_depth_m.npy", final)
    np.save(args.output / "vehicle_mask.npy", assigned)
    write(args.output / "inference.json", dict(
        image=str(args.image), prior=args.prior, seed=args.seed, vehicles=vehicles,
        mean_mode="preserve_mean", shared_distance_module=False,
        angle_input=False, angle_network=False, ground_truth_read=False,
        parameterization="centered(raw shape)" if direct_shape else "centered(prior)+centered(raw residual)",
        background_unchanged=True, coefficient=args.fusion_weight,
        checkpoints={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints},
    ))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, value, title in zip(axes, (rgb, prior, final), ("RGB", "Prior depth (m)", "Refined depth (m)")):
        ax.imshow(value, **({} if value.ndim == 3 else dict(cmap="magma", vmin=0, vmax=80)))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output / "comparison.png", dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
