"""Prepare a sealed right-camera check without scoring any depth refiner."""

import csv
import argparse
import json
import math
import shutil
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from train_depth_baseline import DepthNet
from make_vkitti_manifests import read_table

RUN = Path("runs/angle_distill_v5")
ROOT = Path("data/vkitti2_right_holdout")


def main():
    global ROOT, RUN
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="clone")
    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    ROOT, RUN = args.root, args.run
    torch.set_num_threads(args.threads)
    ROOT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    scene = "Scene20"
    base = f"{scene}/{args.condition}"
    with tarfile.open("data/vkitti_2.0.3_textgt.tar.gz", "r:gz") as archive:
        classes = {
            int(r["trackID"]): r["label"]
            for r in read_table(archive, f"{base}/info.txt")
        }
        poses = {
            (int(r["frame"]), int(r["trackID"])): float(r["alpha"])
            for r in read_table(archive, f"{base}/pose.txt")
            if int(r["cameraID"]) == args.camera
        }
        boxes = [
            r
            for r in read_table(archive, f"{base}/bbox.txt")
            if int(r["cameraID"]) == args.camera and int(r["number_pixels"]) >= 1000
        ]
    rows = []
    for b in boxes:
        frame, track = int(b["frame"]), int(b["trackID"])
        rows.append(
            dict(
                scene=scene,
                frame=frame,
                track_id=track,
                camera=args.camera,
                condition=args.condition,
                class_name=classes[track],
                alpha_rad=math.atan2(
                    math.sin(poses[(frame, track)]), math.cos(poses[(frame, track)])
                ),
                left=int(b["left"]),
                right=int(b["right"]),
                top=int(b["top"]),
                bottom=int(b["bottom"]),
            )
        )
    rows.sort(key=lambda r: (r["frame"], r["track_id"]))
    frames = sorted(set(r["frame"] for r in rows))
    for kind, prefix, extension in [
        ("rgb", "rgb", "jpg"),
        ("depth", "depth", "png"),
        ("instanceSegmentation", "instancegt", "png"),
    ]:
        wanted = {
            f"{base}/frames/{kind}/Camera_{args.camera}/{prefix}_{frame:05d}.{extension}"
            for frame in frames
        }
        found = set()
        with tarfile.open(f"data/vkitti_2.0.3_{kind}.tar") as archive:
            for member in archive:
                if member.name not in wanted:
                    continue
                path = ROOT / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    with archive.extractfile(member) as source, path.open(
                        "wb"
                    ) as target:
                        shutil.copyfileobj(source, target)
                found.add(member.name)
        assert found == wanted
        print(kind, len(found), flush=True)
    if args.extract_only:
        return
    depth = DepthNet().to(args.device).eval()
    depth.load_state_dict(
        torch.load(
            "runs/depth_baseline_v1/best.pt", map_location=args.device, weights_only=False
        )["model"]
    )
    pred_dir = ROOT / "coarse_depth"
    pred_dir.mkdir(exist_ok=True)
    with torch.no_grad():
        for i in range(0, len(frames), 8):
            batch = frames[i : i + 8]
            image = np.stack(
                [
                    np.asarray(
                        Image.open(
                            ROOT
                            / base
                            / f"frames/rgb/Camera_{args.camera}"
                            / f"rgb_{f:05d}.jpg"
                        )
                        .convert("RGB")
                        .resize((640, 192), Image.Resampling.BILINEAR),
                        dtype="float32",
                    ).transpose(2, 0, 1)
                    / 255
                    for f in batch
                ]
            )
            pred = depth(torch.from_numpy(image).to(args.device))[:, 0].cpu().numpy()
            for frame, value in zip(batch, pred):
                np.save(pred_dir / f"depth_{frame:05d}.npy", value)
    paths = {name: ROOT / f"{name}.npy" for name in ["inputs", "target_shape", "valid"]}
    inputs = np.lib.format.open_memmap(
        paths["inputs"], mode="w+", dtype="float32", shape=(len(rows), 7, 128, 128)
    )
    targets = np.lib.format.open_memmap(
        paths["target_shape"], mode="w+", dtype="float32", shape=(len(rows), 128, 128)
    )
    valid = np.lib.format.open_memmap(
        paths["valid"], mode="w+", dtype="bool", shape=(len(rows), 128, 128)
    )
    for i, row in enumerate(rows):
        frame = row["frame"]
        side = 1.25 * max(
            row["right"] - row["left"] + 1, row["bottom"] - row["top"] + 1
        )
        cx = (row["right"] + row["left"]) / 2
        cy = (row["bottom"] + row["top"]) / 2
        box = tuple(
            round(x)
            for x in [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
        )
        with Image.open(
            ROOT / base / f"frames/rgb/Camera_{args.camera}" / f"rgb_{frame:05d}.jpg"
        ) as image:
            width, height = image.size
            rgb = (
                np.asarray(
                    image.convert("RGB")
                    .crop(box)
                    .resize((128, 128), Image.Resampling.BILINEAR),
                    dtype="float32",
                )
                / 255
            )
        z = (
            np.asarray(
                Image.open(
                    ROOT
                    / base
                    / f"frames/depth/Camera_{args.camera}"
                    / f"depth_{frame:05d}.png"
                )
                .crop(box)
                .resize((128, 128), Image.Resampling.NEAREST),
                dtype="float32",
            )
            / 100
        )
        mask = (
            np.asarray(
                Image.open(
                    ROOT
                    / base
                    / f"frames/instanceSegmentation/Camera_{args.camera}"
                    / f"instancegt_{frame:05d}.png"
                )
                .crop(box)
                .resize((128, 128), Image.Resampling.NEAREST)
            )
            == row["track_id"] + 1
        )
        coarse = np.load(pred_dir / f"depth_{frame:05d}.npy")
        coarse_box = tuple(
            round(v * s)
            for v, s in zip(
                box, [coarse.shape[1] / width, coarse.shape[0] / height] * 2
            )
        )
        coarse = np.asarray(
            Image.fromarray(coarse)
            .crop(coarse_box)
            .resize((128, 128), Image.Resampling.BILINEAR)
        )
        good = mask & (z > 0.1) & (z <= 80)
        inputs[i] = np.concatenate(
            (
                rgb.transpose(2, 0, 1),
                coarse[None] / 80,
                mask[None],
                np.zeros((2, 128, 128), dtype="float32"),
            ),
            0,
        )
        targets[i] = (z - z[good].mean()) * good if good.any() else np.zeros_like(z)
        valid[i] = good
    inputs.flush()
    targets.flush()
    valid.flush()
    (ROOT / "vehicles.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (RUN / "right_camera_preparation.json").write_text(
        json.dumps(
            dict(
                scene=scene,
                camera=args.camera,
                condition=args.condition,
                frames=len(frames),
                observations=len(rows),
                purpose="Sealed camera-view confirmation after selecting the student recipe",
                refiner_scores_computed=False,
                prior_device=args.device,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            dict(
                frames=len(frames),
                observations=len(rows),
                refiner_scores_computed=False,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
