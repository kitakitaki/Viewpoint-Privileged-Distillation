"""Native-pixel car-depth evaluation and five-input exports after model freeze."""

from collections import defaultdict
import hashlib

import numpy as np
from PIL import Image
import torch

from cache_v3_priors import crop
from depth_anything_v14 import (
    ROOT,
    DATA,
    metrics,
    read,
    reference_pixels,
    summarize,
    write,
)
from train_mean_offset import MeanOffsetNet
from train_strong_prior_v14 import load, model_path
from train_two_dataset_v3 import centre
from cache_fixed_kitti_masks_v14 import main as recover_masks
from strong_prior_network_v14 import DeployedResidualShapeNet

KINDS = ("direct", "studentB", "studentD", "aux_none", "aux_vkitti", "aux_real")
SEEDS = (42, 7, 123)


def bootstrap(first, second, key):
    assert [(r["frame"], r["object_id"]) for r in first[0]] == [
        (r["frame"], r["object_id"]) for r in second[0]
    ]
    delta = np.mean(
        [[b[key] - a[key] for a, b in zip(x, y)] for x, y in zip(first, second)], axis=0
    )
    frames = sorted({r["frame"] for r in first[0]})
    groups = [
        np.flatnonzero([r["frame"] == frame for r in first[0]]) for frame in frames
    ]
    sums = np.array([delta[g].sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    indices = np.random.default_rng(42).integers(
        0, len(groups), size=(5000, len(groups))
    )
    draws = sums[indices].sum(1) / counts[indices].sum(1)
    baseline = np.mean([np.mean([r[key] for r in values]) for values in first])
    return dict(
        difference_m=float(delta.mean()),
        relative_reduction=float(-delta.mean() / baseline),
        image_cluster_interval_95_m=np.percentile(draws, [2.5, 97.5]).tolist(),
        improved_seeds=int(
            sum(
                np.mean([b[key] - a[key] for a, b in zip(x, y)]) < 0
                for x, y in zip(first, second)
            )
        ),
        improved_images=int((sums < 0).sum()),
        images=len(frames),
    )


@torch.no_grad()
def score():
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    recover_masks()
    torch.cuda.empty_cache()
    rows = read("runs/kitti_confirmation_v13/vehicles.json")
    samples = []
    for row in rows:
        with np.load(row["file"]) as f:
            sample = {k: f[k] for k in f.files}
        prior = np.load(DATA / "kitti/vitb" / f"{row['frame']}.npy")
        sample["x"][3] = crop(prior, row["box"]) / 80
        uv = reference_pixels(row, sample)
        sample["uv"] = uv
        sample["raw_prediction"] = prior[uv[:, 1], uv[:, 0]]
        with np.load(DATA / "kitti/masks" / f"{row['frame']}.npz") as saved:
            mask = saved[str(row["object_id"])]
        sample["native_prior_values"] = prior[mask]
        l, t, r, b = row["box"]
        local = np.zeros((b - t, r - l), dtype=bool)
        x0, y0, x1, y1 = (
            max(l, 0),
            max(t, 0),
            min(r, mask.shape[1]),
            min(b, mask.shape[0]),
        )
        local[y0 - t : y1 - t, x0 - l : x1 - l] = mask[y0:y1, x0:x1]
        assert local.sum() == mask.sum()
        q = uv - [l, t]
        assert local[q[:, 1], q[:, 0]].all()
        sample["native_mask"] = local
        samples.append(sample)
    offset = MeanOffsetNet().cuda().eval()
    offset.load_state_dict(
        torch.load(
            ROOT / "strong_prior/shared_distance/best.pt",
            map_location="cpu",
            weights_only=False,
        )["model"]
    )
    all_records = defaultdict(list)
    flat = []
    for row, sample in zip(rows, samples):
        prediction = np.full_like(
            sample["raw_prediction"], sample["native_prior_values"].mean()
        )
        flat.append(
            dict(
                frame=row["frame"],
                object_id=row["object_id"],
                points=row["points"],
                **metrics(prediction, sample["point_depth_m"], sample["pairs"]),
            )
        )
    write(ROOT / "strong_evaluation/flat_car_vehicles.json", flat)
    frozen = {}
    for seed in SEEDS:
        students = {kind: load(kind, seed, deployed=True) for kind in KINDS}
        records = defaultdict(list)
        for start in range(0, len(rows), 16):
            batch = samples[start : start + 16]
            x = torch.from_numpy(np.stack([s["x"] for s in batch])).cuda()
            a = offset(x).cpu().numpy()
            shapes = {kind: model.shape_forward(x) for kind, model in students.items()}
            for kind in KINDS:
                shape = (
                    0.75 * shapes["studentD"] + 0.25 * shapes[kind]
                    if kind.startswith("aux")
                    else shapes[kind]
                )
                residual = (
                    ((shape - centre(x[:, 3] * 80, x[:, 4])) * x[:, 4]).cpu().numpy()
                )
                for j, sample in enumerate(batch):
                    row = rows[start + j]
                    l, t, r, b = row["box"]
                    uv = sample["uv"] - [l, t]
                    mask = sample["native_mask"]
                    patch = np.asarray(
                        Image.fromarray(residual[j]).resize(
                            (r - l, b - t), Image.Resampling.BILINEAR
                        )
                    ).copy()
                    patch -= patch[mask].mean()
                    inside = mask[uv[:, 1], uv[:, 0]]
                    raw = sample["raw_prediction"]
                    if kind == "direct":
                        mean_only = raw.copy()
                        mean_only[inside] = np.clip(mean_only[inside] + a[j], 0.1, 80)
                        records["mean_only_shared_distance"].append(
                            dict(
                                frame=row["frame"],
                                object_id=row["object_id"],
                                points=row["points"],
                                offset_m=float(a[j]),
                                **metrics(
                                    mean_only, sample["point_depth_m"], sample["pairs"]
                                ),
                            )
                        )
                    for mean_mode in ("preserve_mean", "shared_distance"):
                        prediction = raw.copy()
                        d = a[j] if mean_mode == "shared_distance" else 0.0
                        native_values = sample["native_prior_values"] + patch[mask] + d
                        clipped_values = np.clip(native_values, 0.1, 80)
                        native_mean_drift = float(
                            clipped_values.mean()
                            - sample["native_prior_values"].mean()
                            - d
                        )
                        prediction[inside] = np.clip(
                            prediction[inside]
                            + patch[uv[inside, 1], uv[inside, 0]]
                            + d,
                            0.1,
                            80,
                        )
                        records[f"{kind}_{mean_mode}"].append(
                            dict(
                                frame=row["frame"],
                                object_id=row["object_id"],
                                points=row["points"],
                                offset_m=float(d),
                                native_mean_drift_after_clipping_m=native_mean_drift,
                                clipped_mask_pixels=int(
                                    np.count_nonzero(native_values != clipped_values)
                                ),
                                **metrics(
                                    prediction, sample["point_depth_m"], sample["pairs"]
                                ),
                            )
                        )
        for name, values in records.items():
            write(
                ROOT / "strong_evaluation" / f"{name}_seed{seed}_vehicles.json", values
            )
            summary = summarize(values)
            write(
                ROOT / "strong_evaluation" / f"{name}_seed{seed}_summary.json", summary
            )
            all_records[name].append(values)
            print("STRONG_EVAL", seed, name, summary, flush=True)
        for kind, model in students.items():
            checkpoint = model_path(kind, seed) / "best.pt"
            frozen[f"{kind}_seed{seed}"] = hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            source = load(kind, seed, deployed=False).cpu().eval()
            deployed = DeployedResidualShapeNet().cpu().eval()
            deployed.load_state_dict(model.cpu().state_dict())
            check = torch.from_numpy(np.stack([s["x"] for s in samples[:4]]))
            raw = torch.cat((check, torch.zeros(len(check), 2, 128, 128)), 1)
            error = float(
                (source.shape_forward(raw) - deployed.shape_forward(check)).abs().max()
            )
            assert error < 1e-4
            destination = ROOT / "exports" / f"{kind}_seed{seed}"
            destination.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    model=deployed.state_dict(),
                    input_channels=5,
                    prior="official DA-V2 Metric Outdoor Base",
                    kind=kind,
                    seed=seed,
                    coefficient=0.25 if kind.startswith("aux") else 1.0,
                    source_sha256=frozen[f"{kind}_seed{seed}"],
                ),
                destination / "depth_only.pt",
            )
            write(
                destination / "export_check.json",
                dict(
                    input_channels=5,
                    maximum_cpu_error_m=error,
                    training_heads_removed=True,
                ),
            )
    result = {}
    for name, seed_records in all_records.items():
        values = [summarize(r) for r in seed_records]
        result[name] = {
            k: float(np.mean([r[k] for r in values]))
            for k in (
                "absolute_mae_m",
                "shape_mae_m",
                "mean_distance_error_m",
                "absrel",
                "normalized_shape_mae",
                "depth_order_accuracy",
            )
        }
        result[name]["seed_std"] = {
            k: float(np.std([r[k] for r in values], ddof=1))
            for k in ("absolute_mae_m", "shape_mae_m")
        }
    comparisons = {}
    result["flat_car"] = summarize(flat)
    base = read(ROOT / "external/vitb_vehicles.json")
    for name, values in all_records.items():
        comparisons[f"{name}_vs_DA"] = {
            k: bootstrap([base] * 3, values, k)
            for k in ("absolute_mae_m", "shape_mae_m")
        }
    for mode in ("preserve_mean", "shared_distance"):
        for control in ("direct", "studentB"):
            comparisons[f"studentD_vs_{control}_{mode}"] = {
                k: bootstrap(
                    all_records[f"{control}_{mode}"], all_records[f"studentD_{mode}"], k
                )
                for k in ("absolute_mae_m", "shape_mae_m")
            }
        for control in ("aux_none", "aux_vkitti"):
            comparisons[f"real_vs_{control}_{mode}"] = {
                k: bootstrap(
                    all_records[f"{control}_{mode}"], all_records[f"aux_real_{mode}"], k
                )
                for k in ("absolute_mae_m", "shape_mae_m")
            }
    for kind in (
        "direct",
        "studentB",
        "studentD",
        "aux_none",
        "aux_vkitti",
        "aux_real",
    ):
        comparisons[f"{kind}_vs_mean_only"] = {
            k: bootstrap(
                all_records["mean_only_shared_distance"],
                all_records[f"{kind}_shared_distance"],
                k,
            )
            for k in ("absolute_mae_m", "shape_mae_m")
        }
    comparisons["real_vs_flat_car"] = {
        k: bootstrap([flat] * 3, all_records["aux_real_preserve_mean"], k)
        for k in ("absolute_mae_m", "shape_mae_m")
    }
    write(
        ROOT / "strong_evaluation/final_analysis.json",
        dict(
            results=result,
            comparisons=comparisons,
            models_sha256=frozen,
            cohort="627 fixed cars, original-image reference pixels",
            modes="both fixed mean preservation and common Scene18-selected distance module; no test selection between modes",
            camera_or_angle_inputs=False,
        ),
    )
    print("STRONG_EVALUATION_COMPLETE", flush=True)


if __name__ == "__main__":
    score()
