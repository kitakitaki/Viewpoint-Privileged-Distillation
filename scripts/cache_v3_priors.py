"""Cache frozen depth and predicted vehicle masks; GT is used only for labels."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)
from train_depth_baseline import DepthNet
from train_viewpoint import ViewpointNet, MEAN, STD

RUN = Path("runs/two_dataset_v3")
OUT = Path("data/two_dataset_v3")
SIZE = 128


def crop(array, box, nearest=False):
    return np.asarray(
        Image.fromarray(array)
        .crop(box)
        .resize(
            (SIZE, SIZE),
            Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR,
        )
    ).copy()


def square(box):
    l, t, r, b = box
    side = 1.25 * max(r - l, b - t)
    x = (l + r) / 2
    y = (t + b) / 2
    return tuple(
        round(v) for v in (x - side / 2, y - side / 2, x + side / 2, y + side / 2)
    )


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["vkitti", "realcar"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    segment = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .to(device)
        .eval()
    )
    angle = ViewpointNet().to(device).eval()
    angle.load_state_dict(
        torch.load(
            "runs/viewpoint_v1/best.pt", map_location=device, weights_only=False
        )["model"]
    )
    depth_model = None
    rows = []
    if args.dataset == "vkitti":
        all_frames = read_csv("data/manifests/frames.csv")
        vehicles = defaultdict(list)
        for row in read_csv("data/manifests/vehicles.csv"):
            vehicles[(row["scene"], row["frame"])].append(row)
        selected = []
        for split, n in [("train", 240), ("val", 80), ("test", 120)]:
            items = [r for r in all_frames if r["split"] == split]
            selected.extend(
                items[i]
                for i in np.linspace(0, len(items) - 1, min(n, len(items)), dtype=int)
            )
        (RUN / "vkitti_frames.json").write_text(
            json.dumps(selected, indent=2), encoding="utf-8"
        )
    else:
        depth_model = DepthNet().to(device).eval()
        depth_model.load_state_dict(
            torch.load(
                "runs/depth_baseline_v1/best.pt",
                map_location=device,
                weights_only=False,
            )["model"]
        )
        selection = json.loads((RUN / "sample_selection.json").read_text())
        cars = selection["vehicles"]
        selected = []
        for i, car in enumerate(cars):
            folder = Path("data/3drealcar_sample/HQ200") / car
            for p in sorted(folder.glob("frame_*.jpg")):
                stem = p.stem.split("_")[-1]
                if not all(
                    (folder / f"{prefix}_{stem}.{ext}").exists()
                    for prefix, ext in [
                        ("depth", "png"),
                        ("conf", "png"),
                        ("frame", "json"),
                    ]
                ):
                    continue
                selected.append(
                    dict(
                        split="train" if i < 16 else "val" if i < 20 else "test",
                        scene=car,
                        frame=stem,
                        rgb_path=str(p),
                    )
                )
    for fi, frame in enumerate(selected):
        split, scene, number = frame["split"], frame["scene"], frame["frame"]
        key = f"{args.dataset}_{scene}_{number}".replace(" ", "_")
        path = OUT / (key + ".npz")
        meta = OUT / (key + ".json")
        if path.exists() and meta.exists():
            rows.extend(json.loads(meta.read_text()))
            continue
        rgb_path = (
            Path("data/vkitti2_selected") / frame["rgb_path"]
            if args.dataset == "vkitti"
            else Path(frame["rgb_path"])
        )
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        image = torch.from_numpy(rgb.astype(np.float32).transpose(2, 0, 1) / 255).to(
            device
        )
        with torch.no_grad():
            pred = segment([image])[0]
        candidates = []
        for j, (label, score) in enumerate(
            zip(pred["labels"].tolist(), pred["scores"].tolist())
        ):
            mask = pred["masks"][j, 0].cpu().numpy() >= 0.5
            if label in (3, 6, 8) and score >= 0.5 and mask.sum() >= 1000:
                candidates.append((j, mask, score, label))
        if args.dataset == "realcar" and candidates:
            # The capture target is the large vehicle near the image centre.
            candidates = [
                max(
                    candidates,
                    key=lambda x: x[1].sum()
                    / (
                        1
                        + 4
                        * ((np.argwhere(x[1]).mean(0) / rgb.shape[:2] - 0.5) ** 2).sum()
                    ),
                )
            ]
        if args.dataset == "vkitti":
            truth = (
                np.array(
                    Image.open(Path("data/vkitti2_selected") / frame["depth_path"]),
                    dtype=np.float32,
                )
                / 100
            )
            gtmask = np.array(
                Image.open(Path("data/vkitti2_selected") / frame["mask_path"])
            )
            coarse = np.load(
                Path("data/depth_baseline_predictions")
                / scene
                / f"depth_{int(number):05d}.npy"
            )
            coarse = F.interpolate(
                torch.from_numpy(coarse)[None, None],
                size=truth.shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            confident = np.ones_like(truth, dtype=bool)
        else:
            folder = rgb_path.parent
            raw = np.array(Image.open(folder / f"depth_{number}.png"), dtype=np.float32)
            conf = np.array(Image.open(folder / f"conf_{number}.png"))
            # /1000 is a tested geometric hypothesis; training uses standardized shapes.
            truth = np.array(
                Image.fromarray(raw / 1000).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                )
            )
            confident = (
                np.array(
                    Image.fromarray((conf == 2).astype("uint8")).resize(
                        (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                    )
                )
                > 0
            )
            with torch.no_grad():
                coarse_small = depth_model(
                    F.interpolate(
                        image[None],
                        size=(192, 640),
                        mode="bilinear",
                        align_corners=False,
                    )
                )
            coarse = (
                F.interpolate(
                    coarse_small, size=truth.shape, mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
        arrays = {}
        frame_rows = []
        for index, (j, mask, score, label) in enumerate(candidates):
            box = square(pred["boxes"][j].cpu().tolist())
            rgbc = crop(rgb, box).astype(np.float32) / 255
            mc = crop(mask.astype("uint8"), box, True) > 0
            dc = crop(coarse, box)
            tc = crop(truth, box, True)
            valid = (
                mc
                & crop(confident.astype("uint8"), box, True).astype(bool)
                & (tc > 0.1)
                & (tc <= 80)
            )
            if valid.sum() < 32:
                continue
            inp = np.concatenate((rgbc.transpose(2, 0, 1), dc[None], mc[None]), 0)
            tight = tuple(map(int, pred["boxes"][j].cpu().tolist()))
            car = Image.fromarray(rgb).crop(tight)
            car.thumbnail((224, 224), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (224, 224), (128, 128, 128))
            canvas.paste(car, ((224 - car.width) // 2, (224 - car.height) // 2))
            ai = torch.from_numpy(
                np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255
            )
            with torch.no_grad():
                u = angle(((ai - MEAN) / STD)[None].to(device))[0].cpu().numpy()
            alpha = float(np.arctan2(u[1], u[0]))
            iou = 0.0
            track = -1
            if args.dataset == "vkitti":
                for gt in vehicles[(scene, number)]:
                    gm = gtmask == int(gt["track_id"]) + 1
                    overlap = (
                        np.logical_and(mask, gm).sum() / np.logical_or(mask, gm).sum()
                    )
                    if overlap > iou:
                        iou = overlap
                        alpha = float(gt["alpha_rad"])
                        track = int(gt["track_id"])
            row = dict(
                dataset=args.dataset,
                split=split,
                scene=scene,
                frame=number,
                file=str(path),
                index=index,
                box=box,
                score=score,
                label=label,
                alpha=alpha,
                alpha_source=(
                    "vkitti_gt" if args.dataset == "vkitti" else "viewpoint_v1_pseudo"
                ),
                pseudo_alpha=float(np.arctan2(u[1], u[0])),
                iou=iou,
                track_id=track,
                rgb_path=str(rgb_path),
            )
            arrays[f"x{index}"] = inp.astype("float32")
            arrays[f"z{index}"] = tc.astype("float32")
            arrays[f"v{index}"] = valid
            frame_rows.append(row)
        np.savez_compressed(path, **arrays)
        meta.write_text(json.dumps(frame_rows), encoding="utf-8")
        rows.extend(frame_rows)
        if (fi + 1) % 10 == 0:
            print(
                f"{args.dataset} frames {fi+1}/{len(selected)}, ROIs {len(rows)}",
                flush=True,
            )
    (RUN / f"{args.dataset}_rois.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                dataset=args.dataset,
                frames=len(selected),
                rois=len(rows),
                splits={
                    s: sum(r["split"] == s for r in rows)
                    for s in ["train", "val", "test"]
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
