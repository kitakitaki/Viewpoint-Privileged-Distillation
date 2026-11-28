"""Cache predicted car crops and independent projected laser references."""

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
from train_depth_baseline import DepthNet

RUN = Path("runs/kitti_real_evaluation")
DATA = Path("data/kitti_real_evaluation/training")


def labels(frame):
    result = []
    for index, line in enumerate(
        (DATA / "label_2" / f"{frame}.txt").read_text().splitlines()
    ):
        parts = line.split()
        a = list(map(float, parts[1:]))
        if parts[0] != "Car" or a[0] > 0.5 or a[1] > 2 or a[6] - a[4] < 40:
            continue
        result.append(
            dict(
                index=index,
                class_name=parts[0],
                truncation=a[0],
                occlusion=int(a[1]),
                alpha=a[2],
                box=a[3:7],
                height=a[7],
                width=a[8],
                length=a[9],
                location=a[10:13],
                rotation_y=a[13],
            )
        )
    return result


def laser_points(frame, shape):
    calibration = {}
    for line in (DATA / "calib" / f"{frame}.txt").read_text().splitlines():
        if not line.strip():
            continue
        key, value = line.split(":", 1)
        calibration[key] = np.fromstring(value, sep=" ")
    points = np.fromfile(DATA / "velodyne" / f"{frame}.bin", dtype="float32").reshape(
        -1, 4
    )
    homogeneous = np.concatenate((points[:, :3], np.ones((len(points), 1))), 1)
    camera = (
        homogeneous @ calibration["Tr_velo_to_cam"].reshape(3, 4).T
    ) @ calibration["R0_rect"].reshape(3, 3).T
    image = (
        np.concatenate((camera, np.ones((len(camera), 1))), 1)
        @ calibration["P2"].reshape(3, 4).T
    )
    positive = image[:, 2] > 0.1
    uv = np.zeros((len(camera), 2), dtype=int)
    uv[positive] = np.floor(image[positive, :2] / image[positive, 2:] + 0.5).astype(int)
    h, w = shape
    valid = (
        positive
        & (camera[:, 2] <= 80)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
    )
    camera, uv = camera[valid], uv[valid]
    pixel = uv[:, 1] * w + uv[:, 0]
    order = np.lexsort((camera[:, 2], pixel))
    pixel = pixel[order]
    first = np.r_[True, pixel[1:] != pixel[:-1]]
    order = order[first]
    return camera[order], uv[order]


def inside_car(points, label):
    c, s = np.cos(label["rotation_y"]), np.sin(label["rotation_y"])
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    local = (points - np.asarray(label["location"])) @ rotation
    return (
        (abs(local[:, 0]) <= label["length"] / 2 + 0.1)
        & (abs(local[:, 2]) <= label["width"] / 2 + 0.1)
        & (local[:, 1] >= -label["height"] - 0.05)
        & (local[:, 1] <= -0.1)
    )


def iou(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    return intersection / max(
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection, 1
    )


@torch.no_grad()
def main(cache_root=None):
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    protocol = json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))
    protocol["reference_policy"] = (
        "predicted mask AND labeled 3D car box; exclude lowest 0.1m near ground; at least 30 unique visible laser pixels; no GT supplied to networks"
    )
    protocol["cohort"] = (
        "GT class Car, truncation<=0.5, occlusion<=2, box height>=40 px; predicted car score>=0.5, mask>=1000 pixels, IoU>=0.5"
    )
    (RUN / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    frames = protocol["frame_ids"]
    cache = (
        Path(cache_root)
        if cache_root is not None
        else Path("data/kitti_real_evaluation/rois")
    )
    cache.mkdir(exist_ok=True)
    depth = DepthNet().cuda().eval()
    depth.load_state_dict(
        torch.load(
            "runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False
        )["model"]
    )
    detector = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    rows = []
    frame_counts = []
    for fi, frame in enumerate(frames):
        rgb = np.array(Image.open(DATA / "image_2" / f"{frame}.png").convert("RGB"))
        image = torch.from_numpy(rgb.astype("float32").transpose(2, 0, 1) / 255).cuda()
        prior = depth(
            F.interpolate(
                image[None], size=(192, 640), mode="bilinear", align_corners=False
            )
        )
        prior = (
            F.interpolate(
                prior, size=rgb.shape[:2], mode="bilinear", align_corners=False
            )[0, 0]
            .cpu()
            .numpy()
        )
        detection = detector([image])[0]
        truth = labels(frame)
        points, uv = laser_points(frame, rgb.shape[:2])
        used = set()
        accepted = 0
        for i, (kind, score) in enumerate(
            zip(detection["labels"].tolist(), detection["scores"].tolist())
        ):
            if kind != 3 or score < 0.5:
                continue
            mask = detection["masks"][i, 0].cpu().numpy() >= 0.5
            if mask.sum() < 1000:
                continue
            box_raw = detection["boxes"][i].cpu().tolist()
            matches = [
                (iou(box_raw, t["box"]), t) for t in truth if t["index"] not in used
            ]
            if not matches:
                continue
            overlap, label = max(matches, key=lambda item: item[0])
            if overlap < 0.5:
                continue
            keep = inside_car(points, label) & mask[uv[:, 1], uv[:, 0]]
            car_points, car_uv = points[keep], uv[keep]
            if len(car_points) < 30:
                continue
            used.add(label["index"])
            box = square(box_raw)
            left, top, right, bottom = box
            x = np.concatenate(
                (
                    crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                    crop(prior, box)[None] / 80,
                    crop(mask.astype("uint8"), box, True)[None].astype("float32"),
                ),
                0,
            )
            grid = np.stack(
                (
                    2 * (car_uv[:, 0] - left + 0.5) / (right - left) - 1,
                    2 * (car_uv[:, 1] - top + 0.5) / (bottom - top) - 1,
                ),
                1,
            ).astype("float32")
            rng = np.random.default_rng(int(frame) * 100 + label["index"])
            pairs = rng.integers(0, len(car_points), size=(4000, 2))
            distance = np.linalg.norm(
                (grid[pairs[:, 0]] - grid[pairs[:, 1]]) * 64, axis=1
            )
            dz = car_points[pairs[:, 0], 2] - car_points[pairs[:, 1], 2]
            pairs = pairs[
                (distance >= 8) & (abs(dz) > max(0.05, 0.01 * label["length"]))
            ]
            path = cache / f"{frame}_{label['index']:02d}.npz"
            np.savez_compressed(
                path,
                x=x,
                point_depth_m=car_points[:, 2].astype("float32"),
                sampling_grid=grid,
                pairs=pairs,
            )
            rows.append(
                dict(
                    frame=frame,
                    object_id=label["index"],
                    file=str(path),
                    points=len(car_points),
                    pairs=len(pairs),
                    box=box,
                    mask_pixels=int(mask.sum()),
                    detector_score=score,
                    iou=overlap,
                    alpha_rad=label["alpha"],
                    occlusion=label["occlusion"],
                    truncation=label["truncation"],
                    car_length_m=label["length"],
                )
            )
            accepted += 1
        frame_counts.append(
            dict(frame=frame, labeled_eligible_cars=len(truth), evaluated_cars=accepted)
        )
        if (fi + 1) % 10 == 0:
            print("KITTI cache", fi + 1, len(frames), "cars", len(rows), flush=True)
    (RUN / "vehicles.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary = dict(
        selected_frames=len(frames),
        frames_with_evaluated_cars=len({r["frame"] for r in rows}),
        cars=len(rows),
        laser_points=sum(r["points"] for r in rows),
        pairs=sum(r["pairs"] for r in rows),
        frame_counts=frame_counts,
        refiner_scores_computed=False,
        reference="KITTI measured laser points; not dense depth ground truth",
        model_inputs="RGB, frozen prior, predicted mask only",
    )
    (RUN / "cache_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in summary.items() if k != "frame_counts"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
