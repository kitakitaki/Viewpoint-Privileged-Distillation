"""Score the frozen .25 fusion; never search coefficients on confirmation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from angle_distill_v5 import GeometryData
from evaluate_angle_distill_v5 import RightCameraData
from fusion_student_v8 import ROOT, FusedStudent
from train_two_dataset_v3 import centre, per_mean


def dataset(split):
    folders = dict(
        right="data/vkitti2_right_holdout",
        view15="data/vkitti2_view15_holdout",
        view15right="data/vkitti2_view15right_holdout",
    )
    return RightCameraData(folders[split]) if split in folders else GeometryData(split)


@torch.no_grad()
def score(seed, source, split, save_shapes=False, device="cuda"):
    model = FusedStudent(seed, source).to(device).eval()
    data = dataset(split)
    folder = ROOT / "frozen_fusion" / f"{source}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    cache = (
        np.lib.format.open_memmap(
            folder / f"shape_{split}.npy",
            mode="w+",
            dtype="float32",
            shape=(len(data), 128, 128),
        )
        if save_shapes
        else None
    )
    rows = []
    for x, truth, valid, indices in DataLoader(data, batch_size=16):
        x, truth, valid = x[:, :5].to(device), truth.to(device), valid.to(device)
        prediction = model(x)
        error = centre(prediction, valid) - truth
        mae = per_mean(error.abs(), valid)
        pair = {}
        for step in (1, 8):
            h = valid[:, :, step:] * valid[:, :, :-step]
            v = valid[:, step:, :] * valid[:, :-step, :]
            difference = ((error[:, :, step:] - error[:, :, :-step]).abs() * h).sum(
                (1, 2)
            )
            difference += ((error[:, step:, :] - error[:, :-step, :]).abs() * v).sum(
                (1, 2)
            )
            pair[step] = difference / (h.sum((1, 2)) + v.sum((1, 2))).clamp_min(1)
        if cache is not None:
            cache[indices.numpy()] = prediction.cpu().numpy()
        for j, index in enumerate(indices.tolist()):
            row = data.rows[index]
            rows.append(
                dict(
                    scene=row["scene"],
                    frame=row["frame"],
                    track_id=row["track_id"],
                    alpha_rad=float(row["alpha_rad"]),
                    shape_mae_m=mae[j].item(),
                    difference1_mae_m=pair[1][j].item(),
                    difference8_mae_m=pair[8][j].item(),
                )
            )
    result = dict(
        seed=seed,
        source=source,
        split=split,
        observations=len(data),
        tracks=len(set((r["scene"], str(r["track_id"])) for r in rows)),
        coefficient=0 if source == "base" else 0.25,
        networks=1 if source == "base" else 2,
        inference_inputs=["RGB", "D0/80", "mask"],
        angle_input=False,
        compute_device=device,
        **{
            key: float(np.mean([r[key] for r in rows]))
            for key in ("shape_mae_m", "difference1_mae_m", "difference8_mae_m")
        },
    )
    (folder / f"eval_{split}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (folder / f"vehicle_scores_{split}.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    if cache is not None:
        cache.flush()
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123])
    p.add_argument("--sources", nargs="+", default=["base", "none", "real", "vkitti"])
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--save-shapes", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    torch.backends.cudnn.allow_tf32 = False
    for split in args.splits:
        for seed in args.seeds:
            for source in args.sources:
                score(seed, source, split, args.save_shapes, args.device)
