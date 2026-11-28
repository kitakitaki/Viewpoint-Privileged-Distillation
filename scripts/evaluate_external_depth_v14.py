"""Compare native-resolution metric outputs on the unchanged 627 KITTI cars."""

import argparse
from collections import defaultdict
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from depth_anything_v14 import (
    ROOT,
    DATA,
    infer,
    load_depth,
    metrics,
    read,
    reference_pixels,
    summarize,
    write,
)
from fusion_student_v12 import load_student
from train_depth_baseline import DepthNet
from train_mean_offset import MeanOffsetNet
from train_two_dataset_v3 import centre

COHORT = "runs/kitti_confirmation_v13/vehicles.json"
IMAGES = "data/kitti_confirmation_v13/training/image_2"


def record(row, sample, prediction):
    return dict(
        frame=row["frame"],
        object_id=row["object_id"],
        points=row["points"],
        **metrics(prediction, sample["point_depth_m"], sample["pairs"]),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["vits", "vitb", "current"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    rows = read(COHORT)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["frame"]].append(row)
    records = defaultdict(list)
    if args.model == "current":
        model = DepthNet().cuda().eval()
        model.load_state_dict(
            torch.load(
                "runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False
            )["model"]
        )
        offset = MeanOffsetNet().cuda().eval()
        offset.load_state_dict(
            torch.load(
                "runs/mean_offset_v1/best.pt", map_location="cpu", weights_only=False
            )["model"]
        )
        students = {
            seed: load_student(seed, "real").cuda().eval() for seed in (42, 7, 123)
        }
    else:
        model = load_depth(args.model)
    cache = DATA / "kitti" / args.model
    cache.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for fi, (frame, cars) in enumerate(grouped.items(), 1):
        path = cache / f"{frame}.npy"
        if path.exists():
            prior = np.load(path)
        elif args.model == "current":
            rgb = np.asarray(Image.open(f"{IMAGES}/{frame}.png").convert("RGB"))
            tensor = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255)[
                None
            ].cuda()
            prior = (
                F.interpolate(
                    model(
                        F.interpolate(
                            tensor,
                            size=(192, 640),
                            mode="bilinear",
                            align_corners=False,
                        )
                    ),
                    size=rgb.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
            )
            np.save(path, prior)
        else:
            prior = infer(model, f"{IMAGES}/{frame}.png")
            np.save(path, prior)
        for row in cars:
            with np.load(row["file"]) as f:
                sample = {k: f[k] for k in f.files}
            uv = reference_pixels(row, sample)
            raw_points = prior[uv[:, 1], uv[:, 0]]
            records[args.model].append(record(row, sample, raw_points))
            if args.model != "current":
                continue
            x = torch.from_numpy(sample["x"])[None].cuda()
            a = offset(x)
            l, t, r, b = row["box"]
            mask = (
                np.asarray(
                    Image.fromarray(sample["x"][4].astype("uint8")).resize(
                        (r - l, b - t), Image.Resampling.NEAREST
                    )
                )
                > 0
            )
            q = uv - [l, t]
            inside = mask[q[:, 1], q[:, 0]]
            for seed, student in students.items():
                shape = student(x)
                delta = (
                    (
                        (shape - centre(x[:, 3] * 80, x[:, 4]) + a[:, None, None])
                        * x[:, 4]
                    )[0]
                    .cpu()
                    .numpy()
                )
                patch = np.asarray(
                    Image.fromarray(delta).resize(
                        (r - l, b - t), Image.Resampling.BILINEAR
                    )
                )
                prediction = raw_points.copy()
                prediction[inside] = np.clip(
                    prediction[inside] + patch[q[inside, 1], q[inside, 0]], 0.1, 80
                )
                records[f"ours_seed{seed}"].append(record(row, sample, prediction))
        if fi % 20 == 0:
            print(
                args.model,
                fi,
                len(grouped),
                "seconds",
                round(time.monotonic() - start),
                flush=True,
            )
    for name, values in records.items():
        summary = summarize(values)
        summary.update(
            model=name,
            output_resolution="original image; current refiner uses deployment PIL residual paste",
            test_GT_alignment=False,
            cohort=COHORT,
        )
        write(ROOT / "external" / f"{name}_vehicles.json", values)
        write(ROOT / "external" / f"{name}_summary.json", summary)
        print("EXTERNAL", name, summary, flush=True)


if __name__ == "__main__":
    main()
