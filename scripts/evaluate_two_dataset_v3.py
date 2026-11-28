"""Evaluate automatic ROI corrections pasted into whole frames, including misses."""

import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from train_two_dataset_v3 import RUN, Gate
from vehicle_metrics import vehicle_scores


def paste(depth, record, weight, assigned):
    row = record["row"]
    l, t, r, b = row["box"]
    h, w = depth.shape
    delta = np.asarray(
        Image.fromarray(record["delta"].numpy()).resize(
            (r - l, b - t), Image.Resampling.BILINEAR
        )
    )
    mask = (
        np.asarray(
            Image.fromarray(record["x"][4].numpy().astype("uint8")).resize(
                (r - l, b - t), Image.Resampling.NEAREST
            )
        )
        > 0
    )
    x0, y0, x1, y1 = max(l, 0), max(t, 0), min(r, w), min(b, h)
    submask = mask[y0 - t : y1 - t, x0 - l : x1 - l] & ~assigned[y0:y1, x0:x1]
    correction = delta[y0 - t : y1 - t, x0 - l : x1 - l]
    patch = depth[y0:y1, x0:x1]
    patch[submask] = np.clip(patch[submask] + weight * correction[submask], 0.1, 80)
    assigned[y0:y1, x0:x1] |= submask


def main():
    gate = Gate()
    gate.load_state_dict(torch.load(RUN / "gate.pt", weights_only=False)["model"])
    gate.eval()
    frames = json.loads((RUN / "vkitti_frames.json").read_text())
    scratch = "--scratch-only" in sys.argv
    modes = ["C_scratch"] if scratch else ["B", "C", "D"]
    results = (
        json.loads((RUN / "whole_frame_results.json").read_text()) if scratch else {}
    )
    for split in ["val", "test"]:
        records = {
            mode: torch.load(RUN / f"{mode}_predictions_{split}.pt", weights_only=False)
            for mode in modes
        }
        lookup = {}
        for mode, rows in records.items():
            groups = defaultdict(list)
            for row in rows:
                groups[(row["row"]["scene"], row["row"]["frame"])].append(row)
            lookup[mode] = groups
        totals = {
            name: dict(absrel=0.0, square=0.0, pixels=0, vehicles=[])
            for name in (["C_scratch"] if scratch else ["A", "B", "C", "D", "C_gated"])
        }
        for fi, frame in enumerate([f for f in frames if f["split"] == split]):
            root = Path("data/vkitti2_selected")
            scene, number = frame["scene"], frame["frame"]
            truth = (
                np.array(Image.open(root / frame["depth_path"]), dtype="float32") / 100
            )
            masks = np.array(Image.open(root / frame["mask_path"]))
            small = np.load(
                Path("data/depth_baseline_predictions")
                / scene
                / f"depth_{int(number):05d}.npy"
            )
            d0 = F.interpolate(
                torch.from_numpy(small)[None, None],
                size=truth.shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            valid = (truth > 0.1) & (truth <= 80)
            for name in totals:
                depth = d0.copy()
                assigned = np.zeros_like(valid)
                if name != "A":
                    mode = name.removesuffix("_gated")
                    for record in sorted(
                        lookup[mode][(scene, number)],
                        key=lambda x: x["row"]["score"],
                        reverse=True,
                    ):
                        with torch.no_grad():
                            weight = (
                                gate(record["features"][None])[0, 0].item()
                                if name == "C_gated"
                                else 1.0
                            )
                        paste(depth, record, weight, assigned)
                assert np.array_equal(
                    depth[~assigned], d0[~assigned]
                ), "Background changed"
                total = totals[name]
                diff = depth[valid] - truth[valid]
                total["absrel"] += float(np.abs(diff / truth[valid]).sum())
                total["square"] += float(np.square(diff).sum())
                total["pixels"] += int(valid.sum())
                for score in vehicle_scores(depth, truth, masks):
                    total["vehicles"].append(dict(scene=scene, frame=number, **score))
            if fi % 25 == 0:
                print(split, fi, flush=True)
        summary = {}
        for name, total in totals.items():
            scores = total["vehicles"]
            summary[name] = dict(
                frames=sum(f["split"] == split for f in frames),
                vehicle_observations=len(scores),
                full_absrel=total["absrel"] / total["pixels"],
                full_rmse_m=(total["square"] / total["pixels"]) ** 0.5,
                **{
                    metric: float(np.mean([s[metric] for s in scores]))
                    for metric in [
                        "shape_mae_m",
                        "absolute_mae_m",
                        "gradient_mae_m",
                        "difference8_mae_m",
                    ]
                },
                mean_depth_mae_m=float(
                    np.mean([abs(s["mean_error_m"]) for s in scores])
                ),
            )
            (RUN / f"{name}_{split}_vehicle_scores.json").write_text(
                json.dumps(scores, indent=2), encoding="utf-8"
            )
        results.setdefault(split, {}).update(summary)
        (RUN / "whole_frame_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
