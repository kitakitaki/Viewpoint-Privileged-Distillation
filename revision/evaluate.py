"""Native-pixel evaluation with paired masks, three metrics and fixed cohorts."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from revision.common import RUN, DATA, SEEDS, read, write, sha256
from cache_v3_priors import crop, square
from consolidate_paper_experiments import local_mask
from fusion_student_v8 import load_five_input
from fusion_student_v12 import candidate_folder
from strong_prior_network_v14 import DeployedResidualShapeNet
from train_two_dataset_v3 import centre

MAIN = ("base", "direct", "student0", "angle", "real")
ALL = MAIN + ("aux_none", "aux_road", "raw", "real_no_angle")


def checkpoints(prior, seed):
    if prior == "weak":
        root = Path("runs/angle_distill_v5")
        selection = read(root / "frozen_selection.json")["models"]
        paths = {name: root / selection[key].format(seed=seed) / "best.pt"
                 for name, key in (("direct", "baseline"), ("student0", "plain"), ("angle", "angle"))}
        paths.update(real=candidate_folder(seed, "real") / "best.pt",
                     aux_none=candidate_folder(seed, "none") / "best.pt",
                     aux_road=candidate_folder(seed, "vkitti") / "best.pt")
        for variant, kind in (("raw", "raw"), ("no_angle", "real_no_angle")):
            paths[kind] = next((RUN / "weak" / variant).glob(f"*seed{seed}_*/best.pt"),
                               RUN / "weak" / variant / f"missing_seed{seed}.pt")
        return paths
    root = Path("runs/depth_anything_v14/strong_prior")
    paths = {name: root / f"{kind}_seed{seed}/best.pt" for name, kind in
             (("direct", "direct"), ("student0", "studentB"), ("angle", "studentD"),
              ("real", "aux_real"), ("aux_none", "aux_none"), ("aux_road", "aux_vkitti"))}
    paths.update(raw=RUN / f"da/aux_raw_seed{seed}/best.pt",
                 real_no_angle=Path("runs/review_v16") / f"da/aux_no_angle_seed{seed}/best.pt")
    return paths


def load(path, prior):
    if prior == "weak":
        return load_five_input(path.parent).cuda().eval()
    weights = dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    weights["e0.0.weight"] = weights["e0.0.weight"][:, :5].contiguous()
    model = DeployedResidualShapeNet()
    model.load_state_dict(weights)
    return model.cuda().eval()


@torch.no_grad()
def priors():
    from train_depth_baseline import DepthNet
    from depth_anything_v14 import load_depth, infer
    rows = read(RUN / "kitti/vehicles.json")
    frames = sorted({r["frame"] for r in rows})
    for prior in ("weak", "da"):
        if prior == "weak":
            model = DepthNet(pretrained=False).cuda().eval()
            model.load_state_dict(torch.load("runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False)["model"])
        else:
            model = load_depth("vitb")
        folder = DATA / "kitti/priors" / prior
        folder.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames):
            file = folder / f"{frame}.npy"
            if file.exists():
                continue
            image = DATA / f"kitti/training/image_2/{frame}.png"
            if prior == "da":
                prediction = infer(model, image)
            else:
                rgb = np.array(Image.open(image).convert("RGB"), dtype="float32") / 255
                tensor = torch.from_numpy(rgb.transpose(2, 0, 1))[None].cuda()
                prediction = F.interpolate(model(F.interpolate(tensor, (192, 640), mode="bilinear", align_corners=False)),
                    rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            np.save(file, prediction)
            if i % 40 == 0:
                print("KITTI_PRIORS", prior, i, len(frames), flush=True)
        del model
        torch.cuda.empty_cache()


@lru_cache(maxsize=12)
def frame_data(prior, split, frame):
    if split == "scene20":
        root = Path("data/vkitti2_selected/Scene20/clone/frames")
        rgb = np.array(Image.open(root / f"rgb/Camera_0/rgb_{frame}.jpg").convert("RGB"))
        depth = np.array(Image.open(root / f"depth/Camera_0/depth_{frame}.png"), dtype="float32") / 100
        labels = np.array(Image.open(root / f"instanceSegmentation/Camera_0/instancegt_{frame}.png"))
        if prior == "weak":
            small = np.load(f"data/depth_baseline_predictions/Scene20/depth_{frame}.npy")
            predicted = F.interpolate(torch.from_numpy(small)[None, None], size=depth.shape,
                                      mode="bilinear", align_corners=False)[0, 0].numpy()
        else:
            predicted = np.load(f"data/depth_anything_v14/virtual_frames/Scene20/{frame}.npy")
        with np.load(DATA / f"scene20/{frame}.npz") as saved:
            masks = {key: saved[key] for key in saved.files}
        return rgb, predicted, depth, labels, masks
    rgb = np.array(Image.open(DATA / f"kitti/training/image_2/{frame}.png").convert("RGB"))
    predicted = np.load(DATA / f"kitti/priors/{prior}/{frame}.npy")
    return rgb, predicted


def sample(row, prior, split, source):
    frame = frame_data(prior, split, row["frame"])
    rgb, predicted = frame[:2]
    if split == "scene20":
        depth, labels, masks = frame[2:]
        pred_mask = masks[str(row["object_id"])]
        gt = labels == row["object_id"] + 1
        valid = gt & pred_mask & (depth > .1) & (depth <= 80)
        yy, xx = np.nonzero(valid)
        uv, truth = np.stack((xx, yy), 1), depth[valid]
        mask = gt if source == "gt" else pred_mask
        if source == "gt":
            gy, gx = np.nonzero(gt)
            box = square((gx.min(), gy.min(), gx.max()+1, gy.max()+1))
        else:
            box = row["box"]
    else:
        with np.load(row["cache"]) as cached:
            mask, uv, truth = cached["native_mask"], cached["uv"], cached["depth"]
        box = row["box"]
    x = np.concatenate((crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                        crop(predicted, box)[None] / 80,
                        crop(mask.astype("uint8"), box, True)[None].astype("float32")), 0)
    l, t, r, b = box
    native = local_mask(mask, box)
    yy, xx = np.nonzero(native)
    positions = uv - [l, t]
    assert native[positions[:, 1], positions[:, 0]].all()
    return dict(x=x, truth=truth, prior=predicted[uv[:, 1], uv[:, 0]],
                mask_prior=predicted[yy+t, xx+l], local_mask=native,
                uv=positions, box=box)


def metrics(prediction, truth):
    p, z = np.asarray(prediction, dtype="float64"), np.asarray(truth, dtype="float64")
    return dict(absolute_mae_m=float(np.abs(p-z).mean()),
                shape_mae_m=float(np.abs((p-p.mean())-(z-z.mean())).mean()),
                mean_depth_mae_m=float(abs(p.mean()-z.mean())))


@torch.no_grad()
def score(prior, split, source, methods, output_root=None,
          checkpoint_provider=None, model_loader=None, fusion_weight=.25,
          metric_function=None):
    measure = metric_function or metrics
    rows = read(RUN / split / "vehicles.json")
    output = (Path(output_root) if output_root else RUN) / f"evaluation/{prior}/{split}_{source}"
    output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        names = [name for name in methods if name != "base" and not (output / f"{name}_seed{seed}.json").exists()]
        base_needed = "base" in methods and not (output / "base.json").exists()
        if not names and not base_needed:
            continue
        paths = (checkpoint_provider or checkpoints)(prior, seed)
        required = set(names)
        if any(name in names for name in ("real", "aux_none", "aux_road", "raw")):
            required.add("angle")
        if "real_no_angle" in names:
            required.add("student0")
        models = {name: (model_loader or load)(paths[name], prior) for name in required}
        records = defaultdict(list)
        for start in range(0, len(rows), 16):
            current_rows = rows[start:start+16]
            batch = [sample(row, prior, split, source) for row in current_rows]
            x = torch.from_numpy(np.stack([s["x"] for s in batch])).cuda()
            shapes = {key: model(x) if prior == "weak" else model.shape_forward(x)
                      for key, model in models.items()}
            coarse = centre(x[:, 3] * 80, x[:, 4])
            for name in names:
                shape = shapes[name]
                if name in ("real", "aux_none", "aux_road", "raw", "real_no_angle"):
                    base = "student0" if name == "real_no_angle" else "angle"
                    shape = (1-fusion_weight) * shapes[base] + fusion_weight * shape
                residuals = (shape - coarse).cpu().numpy()
                for row, one, residual in zip(current_rows, batch, residuals):
                    l, t, r, b = one["box"]
                    patch = np.array(Image.fromarray(residual).resize((r-l, b-t), Image.Resampling.BILINEAR))
                    native = one["local_mask"]
                    patch -= patch[native].mean()
                    uv = one["uv"]
                    raw = one["prior"] + patch[uv[:, 1], uv[:, 0]]
                    predicted = np.clip(raw, .1, 80)
                    shift = patch[native].mean(dtype=np.float64)
                    mask_values = one["mask_prior"] + patch[native]
                    clipped = np.clip(mask_values, .1, 80)
                    records[name].append(dict(frame=row["frame"], object_id=row["object_id"],
                        reference_pixels=len(one["truth"]), **measure(predicted, one["truth"]),
                        full_mask_mean_shift_before_clip_m=float(shift),
                        full_mask_mean_shift_after_clip_m=float(np.mean(clipped.astype("float64") - one["mask_prior"])),
                        clipped_mask_pixels=int(np.count_nonzero(mask_values != clipped))))
            if base_needed:
                for row, one in zip(current_rows, batch):
                    records["base"].append(dict(frame=row["frame"], object_id=row["object_id"],
                        reference_pixels=len(one["truth"]), **measure(one["prior"], one["truth"])))
            if start % 480 == 0:
                print("EVALUATE", prior, split, source, seed, start, len(rows), names, flush=True)
        for name, values in records.items():
            write(output / ("base.json" if name == "base" else f"{name}_seed{seed}.json"), values)
        write(output / f"sources_seed{seed}.json", {str(paths[name]): sha256(paths[name]) for name in required})
        del models
        torch.cuda.empty_cache()
    print("SCORED", prior, split, source, methods, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("priors", "score"))
    parser.add_argument("--prior", choices=("weak", "da"))
    parser.add_argument("--split", choices=("scene20", "kitti"))
    parser.add_argument("--mask-source", choices=("gt", "pred"), default="pred")
    parser.add_argument("--methods", nargs="+", choices=ALL, default=list(MAIN))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == "priors":
        priors()
    else:
        score(args.prior, args.split, args.mask_source, args.methods)


if __name__ == "__main__":
    main()
