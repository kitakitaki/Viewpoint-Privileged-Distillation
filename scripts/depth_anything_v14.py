"""Official Depth Anything V2 metric inference and shared evaluation helpers."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path("runs/depth_anything_v14")
DATA = Path("data/depth_anything_v14")
VENDOR = Path("third_party/depth_anything_v2/metric_depth")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def load_depth(encoder="vitb", device="cuda"):
    sys.path.insert(0, str(VENDOR.resolve()))
    from depth_anything_v2.dpt import DepthAnythingV2

    configs = dict(
        vits=dict(features=64, out_channels=[48, 96, 192, 384]),
        vitb=dict(features=128, out_channels=[96, 192, 384, 768]),
    )
    model = DepthAnythingV2(encoder=encoder, max_depth=80, **configs[encoder])
    path = (
        Path("data/pretrained/depth_anything_v2")
        / f"depth_anything_v2_metric_vkitti_{encoder}.pth"
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def infer(model, rgb_path):
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    return model.infer_image(
        np.ascontiguousarray(rgb[:, :, ::-1]), input_size=518
    ).astype("float32")


def reference_pixels(row, sample):
    l, t, r, b = row["box"]
    grid = sample["sampling_grid"]
    uv = (grid + 1) * np.array([(r - l) / 2, (b - t) / 2]) + [l - 0.5, t - 0.5]
    assert np.max(np.abs(uv - np.rint(uv))) < 0.001
    return np.rint(uv).astype(int)


def metrics(prediction, truth, pairs):
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    p, z = prediction - prediction.mean(), truth - truth.mean()
    pn = p / max(float(np.sqrt(np.mean(p * p))), 1e-6)
    zn = z / max(float(np.sqrt(np.mean(z * z))), 1e-6)
    if len(pairs):
        dp = prediction[pairs[:, 0]] - prediction[pairs[:, 1]]
        dz = truth[pairs[:, 0]] - truth[pairs[:, 1]]
        correct = float(np.sum((dp * dz > 0) + 0.5 * (dp == 0)))
    else:
        correct = 0.0
    return dict(
        absolute_mae_m=float(np.mean(np.abs(prediction - truth))),
        shape_mae_m=float(np.mean(np.abs(p - z))),
        mean_distance_error_m=float(abs(prediction.mean() - truth.mean())),
        absrel=float(np.mean(np.abs(prediction - truth) / truth)),
        rmse_m=float(np.sqrt(np.mean((prediction - truth) ** 2))),
        normalized_shape_mae=float(np.mean(np.abs(pn - zn))),
        pairs=len(pairs),
        correct=correct,
    )


def summarize(records):
    keys = (
        "absolute_mae_m",
        "shape_mae_m",
        "mean_distance_error_m",
        "absrel",
        "rmse_m",
        "normalized_shape_mae",
    )
    return dict(
        cars=len(records),
        images=len({r["frame"] for r in records}),
        points=sum(r["points"] for r in records),
        **{k: float(np.mean([r[k] for r in records])) for k in keys},
        depth_order_accuracy=sum(r["correct"] for r in records)
        / max(1, sum(r["pairs"] for r in records)),
        averaging="vehicle-instance equal; same fixed reference pixels; raw metres without GT alignment",
    )
