"""Frozen real-road transfer scoring at independent measured laser pixels."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fusion_student_v8 import FusedStudent

RUN = Path("runs/kitti_real_evaluation")


@torch.no_grad()
def score(seed, source, model_selection="frozen v8 before KITTI access"):
    rows = json.loads((RUN / "vehicles.json").read_text(encoding="utf-8"))
    model = FusedStudent(seed, source).cuda().eval()
    records = []
    for start in range(0, len(rows), 16):
        current = rows[start : start + 16]
        samples = []
        for row in current:
            with np.load(row["file"]) as f:
                samples.append({k: f[k] for k in f.files})
        x = torch.from_numpy(np.stack([s["x"] for s in samples])).cuda()
        prediction = model(x)
        for j, (row, sample) in enumerate(zip(current, samples)):
            grid = torch.from_numpy(sample["sampling_grid"])[None, :, None, :].cuda()
            value = F.grid_sample(
                prediction[j : j + 1, None],
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )[0, 0, :, 0]
            truth = torch.from_numpy(sample["point_depth_m"]).cuda()
            pred = value - value.mean()
            target = truth - truth.mean()
            pn = pred / pred.square().mean().sqrt().clamp_min(1e-6)
            tn = target / target.square().mean().sqrt().clamp_min(1e-6)
            pairs = torch.from_numpy(sample["pairs"]).long().cuda()
            if len(pairs):
                dp = value[pairs[:, 0]] - value[pairs[:, 1]]
                dz = truth[pairs[:, 0]] - truth[pairs[:, 1]]
                correct = float(
                    ((dp * dz > 0).float() + 0.5 * (dp == 0).float()).sum().item()
                )
            else:
                correct = 0.0
            records.append(
                dict(
                    frame=row["frame"],
                    object_id=row["object_id"],
                    points=row["points"],
                    alpha_rad=row["alpha_rad"],
                    shape_mae_m=(pred - target).abs().mean().item(),
                    normalized_shape_mae=(pn - tn).abs().mean().item(),
                    shape_correlation=(pn * tn).mean().item(),
                    pairs=len(pairs),
                    correct=correct,
                )
            )
    summary = dict(
        seed=seed,
        source=source,
        cars=len(records),
        frames=len({r["frame"] for r in records}),
        laser_points=sum(r["points"] for r in records),
        **{
            k: float(np.mean([r[k] for r in records]))
            for k in ("shape_mae_m", "normalized_shape_mae", "shape_correlation")
        },
        depth_order_accuracy=sum(r["correct"] for r in records)
        / max(sum(r["pairs"] for r in records), 1),
        model_selection=model_selection,
        inference_angles=False,
        gt_input_to_refiner=False,
    )
    (RUN / f"{source}_seed{seed}_scores.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (RUN / f"{source}_seed{seed}_vehicles.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)
    return summary, records


def compare(first, second):
    differences = []
    for a, b in zip(first, second):
        assert [(r["frame"], r["object_id"]) for r in a] == [
            (r["frame"], r["object_id"]) for r in b
        ]
        differences.append([y["shape_mae_m"] - x["shape_mae_m"] for x, y in zip(a, b)])
    delta = np.mean(differences, axis=0)
    frames = sorted({r["frame"] for r in first[0]})
    groups = [
        np.flatnonzero([r["frame"] == frame for r in first[0]]) for frame in frames
    ]
    sums = np.array([delta[g].sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(groups), size=(5000, len(groups)))
    draws = sums[indices].sum(1) / counts[indices].sum(1)
    return dict(
        real_minus_control_shape_mae_m=float(delta.mean()),
        image_cluster_interval_95_m=np.percentile(draws, [2.5, 97.5]).tolist(),
        frames=len(frames),
        improved_images=int((sums < 0).sum()),
    )


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    results, vehicles = {}, {}
    for source in ("base", "none", "vkitti", "real"):
        values = []
        vehicles[source] = []
        for seed in (42, 7, 123):
            result, rows = score(seed, source)
            values.append(result)
            vehicles[source].append(rows)
        results[source] = dict(
            mean_shape_mae_m=float(np.mean([r["shape_mae_m"] for r in values])),
            std_shape_mae_m=float(np.std([r["shape_mae_m"] for r in values], ddof=1)),
            normalized_shape_mae=float(
                np.mean([r["normalized_shape_mae"] for r in values])
            ),
            depth_order_accuracy=float(
                np.mean([r["depth_order_accuracy"] for r in values])
            ),
            seeds={str(r["seed"]): r for r in values},
        )
    comparisons = {
        source: compare(vehicles[source], vehicles["real"])
        for source in ("base", "none", "vkitti")
    }
    for source, comparison in comparisons.items():
        comparison["relative_shape_reduction"] = (
            1
            - results["real"]["mean_shape_mae_m"] / results[source]["mean_shape_mae_m"]
        )
        comparison["real_improved_seeds"] = sum(
            results["real"]["seeds"][str(seed)]["shape_mae_m"]
            < results[source]["seeds"][str(seed)]["shape_mae_m"]
            for seed in (42, 7, 123)
        )
    summary = dict(
        results=results,
        comparisons=comparisons,
        role="external real-road audit only; no fine-tuning or model selection",
        reference="measured sparse laser points within labeled cars and predicted masks; not dense ground truth",
    )
    (RUN / "final_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("KITTI_FINAL", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
