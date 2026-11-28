"""Read held-out angle accuracy of a training-only bottleneck head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ray_shape_v8 import RUN, RayNet, RealData, RoadData, read_json
from train_feature_distill_v5 import capture


@torch.no_grad()
def diagnose(folder, checkpoint_name="best.pt", device="cuda"):
    checkpoint = torch.load(
        folder / checkpoint_name, map_location="cpu", weights_only=False
    )
    model = RayNet().to(device).eval()
    model.use_rays = checkpoint["rays"]
    model.load_state_dict(checkpoint["model"])
    head = nn.Linear(128, 2).to(device).eval()
    head.load_state_dict(checkpoint["angle_head"])
    features = capture(model)
    labels = {
        (r["car"], r["frame"]): r["alpha_rad"]
        for r in read_json(RUN / "geometric_angles.json")["rows"]
    }
    scores = {}
    for domain, data in (
        ("road_validation", RoadData("val")),
        ("real_validation", RealData("val")),
    ):
        if domain.startswith("road"):
            alpha = [float(r["alpha_rad"]) for r in data.rows]
        else:
            alpha = [
                labels[(data.rows[i]["car"], data.rows[i]["frame"])]
                for i in data.indices
            ]
        errors = []
        for x, _, _, ids in DataLoader(data, batch_size=16):
            x = x.to(device)
            model.shape_forward(x)
            feature = features["middle"]
            weight = F.interpolate(x[:, 4:5], size=feature.shape[-2:], mode="area")
            pooled = (feature * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)
            vector = head(pooled)
            predicted = torch.atan2(vector[:, 1], vector[:, 0])
            target = torch.tensor([alpha[i] for i in ids], device=device)
            difference = predicted - target
            errors.extend(
                torch.atan2(difference.sin(), difference.cos()).abs().rad2deg().tolist()
            )
        scores[domain] = dict(
            images=len(data),
            mean_angle_error_deg=float(np.mean(errors)),
            median_angle_error_deg=float(np.median(errors)),
        )
    result = dict(
        checkpoint_epoch=checkpoint["epoch"],
        checkpoint=checkpoint_name,
        source=checkpoint["source"],
        diagnostics=scores,
        role="diagnostic only; checkpoint selected on Scene18 depth shape",
    )
    (folder / f"view_diagnostic_{Path(checkpoint_name).stem}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    for folder in args.folders:
        for name in ("best.pt", "last.pt"):
            diagnose(folder, name, args.device)
