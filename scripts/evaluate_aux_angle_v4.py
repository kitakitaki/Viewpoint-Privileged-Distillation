"""Score the frozen v4 models on crops and original full-resolution frames."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from train_aux_angle_v4 import RUN, AuxShapeNet, VehicleData
from train_two_dataset_v3 import centre, per_mean
from train_mean_offset import MeanOffsetNet
from evaluate_fused_refinement import crop_box
from evaluate_two_dataset_v3 import paste as paste_residual
from vehicle_metrics import vehicle_scores


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_model(folder):
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    model = AuxShapeNet().cuda()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def crop_scores(folder, split):
    model, checkpoint = load_model(folder)
    data = VehicleData(split)
    rows = []
    predictions = np.lib.format.open_memmap(
        folder / f"shape_{split}.npy",
        mode="w+",
        dtype="float32",
        shape=(len(data), 128, 128),
    )
    for raw, target, valid, direction, indices in DataLoader(data, batch_size=24):
        raw, target, valid = raw.cuda(), target.cuda(), valid.cuda()
        # The depth forward path accepts no label and executes no angle head.
        shape = model(raw)
        shape_error = per_mean((centre(shape, valid) - target).abs(), valid)
        flat_error = per_mean(target.abs(), valid)
        difference = shape - target
        step = 8
        mh = valid[:, :, step:] * valid[:, :, :-step]
        mv = valid[:, step:, :] * valid[:, :-step, :]
        pair_error = (
            ((difference[:, :, step:] - difference[:, :, :-step]).abs() * mh).sum(
                (1, 2)
            )
            + ((difference[:, step:, :] - difference[:, :-step, :]).abs() * mv).sum(
                (1, 2)
            )
        ) / (mh.sum((1, 2)) + mv.sum((1, 2))).clamp_min(1)
        predictions[indices.numpy()] = shape.cpu().numpy()
        for j, index in enumerate(indices.tolist()):
            row = data.rows[index]
            rows.append(
                dict(
                    scene=row["scene"],
                    frame=row["frame"],
                    track_id=row["track_id"],
                    shape_mae_m=shape_error[j].item(),
                    flat_shape_mae_m=flat_error[j].item(),
                    difference8_mae_m=pair_error[j].item(),
                )
            )
    predictions.flush()
    del predictions
    summary = dict(
        observations=len(rows),
        tracks=len(set((r["scene"], r["track_id"]) for r in rows)),
        checkpoint_epoch=checkpoint["epoch"],
        shape_mae_m=float(np.mean([r["shape_mae_m"] for r in rows])),
        flat_shape_mae_m=float(np.mean([r["flat_shape_mae_m"] for r in rows])),
        difference8_mae_m=float(np.mean([r["difference8_mae_m"] for r in rows])),
    )
    (folder / f"roi_{split}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (folder / f"roi_vehicles_{split}.json").write_text(
        json.dumps(rows), encoding="utf-8"
    )
    print(folder.name, split, json.dumps(summary), flush=True)
    return summary


def paste_shape(depth, shape, row, masks, offset):
    l, t, r, b = crop_box(row)
    resized = np.asarray(
        Image.fromarray(shape.astype("float32")).resize(
            (r - l, b - t), Image.Resampling.BILINEAR
        )
    )
    x0, y0, x1, y1 = (
        max(l, 0),
        max(t, 0),
        min(r, depth.shape[1]),
        min(b, depth.shape[0]),
    )
    inside = masks[y0:y1, x0:x1] == int(row["track_id"]) + 1
    if not inside.any():
        return
    patch = resized[y0 - t : y1 - t, x0 - l : x1 - l]
    region = depth[y0:y1, x0:x1]
    # Mask-based means use no GT depth validity information.
    mean = region[inside].mean()
    region[inside] = mean + offset + patch[inside] - patch[inside].mean()


def whole_frames(folders, split):
    frames = [r for r in read_csv("data/manifests/frames.csv") if r["split"] == split]
    vehicles = [
        r for r in read_csv("data/manifests/vehicles.csv") if r["split"] == split
    ]
    grouped = defaultdict(list)
    for i, row in enumerate(vehicles):
        grouped[(row["scene"], row["frame"])].append((i, row))
    offsets = {
        (r["scene"], r["frame"], r["track_id"]): float(r["predicted_offset_m"])
        for r in read_csv(f"runs/mean_offset_v1/predictions_{split}.csv")
    }
    shapes = {
        name: np.load(folder / f"shape_{split}.npy", mmap_mode="r")
        for name, folder in folders.items()
    }
    names = ["A", "Flat"] + list(folders)
    totals = {name: dict(absrel=0.0, square=0.0, pixels=0, scores=[]) for name in names}
    for fi, frame in enumerate(frames):
        root = Path("data/vkitti2_selected")
        truth = (
            np.asarray(Image.open(root / frame["depth_path"]), dtype="float32") / 100
        )
        masks = np.asarray(Image.open(root / frame["mask_path"]))
        small = np.load(
            Path("data/depth_baseline_predictions")
            / frame["scene"]
            / f"depth_{int(frame['frame']):05d}.npy"
        )
        prior = F.interpolate(
            torch.from_numpy(small)[None, None],
            size=truth.shape,
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()
        valid = (truth > 0.1) & (truth <= 80)
        for name in names:
            prediction = prior.copy()
            if name != "A":
                for i, row in grouped[(frame["scene"], frame["frame"])]:
                    shape = (
                        np.zeros((128, 128), dtype="float32")
                        if name == "Flat"
                        else shapes[name][i]
                    )
                    offset = offsets[(row["scene"], row["frame"], row["track_id"])]
                    paste_shape(prediction, shape, row, masks, offset)
            diff = prediction[valid] - truth[valid]
            total = totals[name]
            total["absrel"] += float(np.abs(diff / truth[valid]).sum())
            total["square"] += float(np.square(diff).sum())
            total["pixels"] += int(valid.sum())
            for score in vehicle_scores(prediction, truth, masks):
                total["scores"].append(
                    dict(scene=frame["scene"], frame=frame["frame"], **score)
                )
        if (fi + 1) % 100 == 0:
            print("original resolution", split, fi + 1, len(frames), flush=True)
    results = {}
    for name, total in totals.items():
        scores = total["scores"]
        results[name] = dict(
            frames=len(frames),
            observations=len(scores),
            full_absrel=total["absrel"] / total["pixels"],
            full_rmse_m=(total["square"] / total["pixels"]) ** 0.5,
            mean_depth_mae_m=float(np.mean([abs(r["mean_error_m"]) for r in scores])),
            **{
                metric: float(np.mean([r[metric] for r in scores]))
                for metric in [
                    "shape_mae_m",
                    "difference8_mae_m",
                    "gradient_mae_m",
                    "absolute_mae_m",
                ]
            },
        )
        (RUN / f"original_{name}_{split}_vehicles.json").write_text(
            json.dumps(scores), encoding="utf-8"
        )
    return results


@torch.no_grad()
def predicted_masks(folders, split):
    old = Path("runs/two_dataset_v3")
    all_rows = json.loads((old / "vkitti_rois.json").read_text())
    rows = [r for r in all_rows if r["split"] == split]
    frame_rows = [
        r
        for r in json.loads((old / "vkitti_frames.json").read_text())
        if r["split"] == split
    ]
    distance = MeanOffsetNet().cuda().eval()
    distance.load_state_dict(
        torch.load(
            "runs/mean_offset_v1/best.pt", map_location="cuda", weights_only=False
        )["model"]
    )
    outputs = {}
    for name, folder in folders.items():
        model, _ = load_model(folder)
        grouped = defaultdict(list)
        for start in range(0, len(rows), 24):
            batch = rows[start : start + 24]
            arrays = []
            for row in batch:
                with np.load(row["file"]) as f:
                    arrays.append(f[f"x{row['index']}"].copy())
            raw = torch.from_numpy(np.stack(arrays)).cuda()
            shape = model(raw)
            normalized = raw.clone()
            normalized[:, 3] /= 80
            offset = distance(normalized)
            correction = (
                shape - centre(raw[:, 3], raw[:, 4]) + offset[:, None, None]
            ) * raw[:, 4]
            for j, row in enumerate(batch):
                grouped[(row["scene"], row["frame"])].append(
                    dict(row=row, x=raw[j].cpu(), delta=correction[j].cpu())
                )
        total = dict(absrel=0.0, square=0.0, pixels=0, scores=[])
        for frame in frame_rows:
            root = Path("data/vkitti2_selected")
            truth = (
                np.asarray(Image.open(root / frame["depth_path"]), dtype="float32")
                / 100
            )
            masks = np.asarray(Image.open(root / frame["mask_path"]))
            small = np.load(
                Path("data/depth_baseline_predictions")
                / frame["scene"]
                / f"depth_{int(frame['frame']):05d}.npy"
            )
            prior = F.interpolate(
                torch.from_numpy(small)[None, None],
                size=truth.shape,
                mode="bilinear",
                align_corners=False,
            )[0, 0].numpy()
            prediction = prior.copy()
            assigned = np.zeros_like(truth, dtype=bool)
            for record in sorted(
                grouped[(frame["scene"], frame["frame"])],
                key=lambda r: r["row"]["score"],
                reverse=True,
            ):
                paste_residual(prediction, record, 1.0, assigned)
            assert np.array_equal(prediction[~assigned], prior[~assigned])
            valid = (truth > 0.1) & (truth <= 80)
            diff = prediction[valid] - truth[valid]
            total["absrel"] += float(np.abs(diff / truth[valid]).sum())
            total["square"] += float(np.square(diff).sum())
            total["pixels"] += int(valid.sum())
            for score in vehicle_scores(prediction, truth, masks):
                total["scores"].append(
                    dict(scene=frame["scene"], frame=frame["frame"], **score)
                )
        scores = total["scores"]
        outputs[name] = dict(
            frames=len(frame_rows),
            observations=len(scores),
            shape_mae_m=float(np.mean([r["shape_mae_m"] for r in scores])),
            difference8_mae_m=float(np.mean([r["difference8_mae_m"] for r in scores])),
            full_absrel=total["absrel"] / total["pixels"],
            full_rmse_m=(total["square"] / total["pixels"]) ** 0.5,
        )
        (RUN / f"predicted_mask_{name}_{split}_vehicles.json").write_text(
            json.dumps(scores), encoding="utf-8"
        )
        print("predicted masks", name, split, json.dumps(outputs[name]), flush=True)
    return outputs


def bootstrap_difference(first, second):
    groups = defaultdict(list)
    for a, b in zip(first, second):
        assert (a["scene"], a["frame"], str(a["track_id"])) == (
            b["scene"],
            b["frame"],
            str(b["track_id"]),
        )
        groups[(a["scene"], str(a["track_id"]))].append(
            b["shape_mae_m"] - a["shape_mae_m"]
        )
    values = list(groups.values())
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        indices = rng.integers(0, len(values), len(values))
        draws.append(float(np.mean(np.concatenate([values[i] for i in indices]))))
    return dict(
        second_minus_first_m=float(np.mean(np.concatenate(values))),
        track_cluster_interval_95_m=np.percentile(draws, [2.5, 97.5]).tolist(),
        tracks=len(values),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["crops", "frames", "predicted"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    args = parser.parse_args()
    torch.set_num_threads(4)
    selection = json.loads((RUN / "selection.json").read_text())

    def folders(seed):
        return {
            m: RUN / f"{m}_l{l:g}_seed{seed}"
            for m, l in [
                ("B", 0.0),
                ("G", 0.1),
                ("S", selection["spatial_strength"]),
                ("P", selection["spatial_strength"]),
            ]
        }

    if args.stage == "crops":
        result_file = RUN / "crop_results.json"
        summaries = json.loads(result_file.read_text()) if result_file.exists() else {}
        for seed in args.seeds:
            summaries[str(seed)] = {}
            for mode, folder in folders(seed).items():
                summaries[str(seed)][mode] = {
                    split: crop_scores(folder, split) for split in ["val", "test"]
                }
                model, _ = load_model(folder)
                model.global_angle = nn.Identity()
                model.spatial_angle = nn.Identity()
                torch.save(
                    dict(
                        model=model.state_dict(),
                        mode=mode,
                        seed=seed,
                        inference_inputs=["RGB", "prior depth", "vehicle mask"],
                    ),
                    folder / "depth_only.pt",
                )
        (RUN / "crop_results.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8"
        )
    elif args.stage == "frames":
        results = {split: whole_frames(folders(42), split) for split in ["val", "test"]}
        results["paired_test"] = {
            mode: bootstrap_difference(
                json.loads((RUN / "original_B_test_vehicles.json").read_text()),
                json.loads((RUN / f"original_{mode}_test_vehicles.json").read_text()),
            )
            for mode in ["G", "S", "P"]
        }
        (RUN / "whole_frame_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(json.dumps(results, indent=2))
    else:
        results = {
            split: predicted_masks(folders(42), split) for split in ["val", "test"]
        }
        (RUN / "predicted_mask_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
