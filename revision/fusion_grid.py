"""Select output-fusion weights on the fixed Scene18 validation crops."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from revision.common import SEEDS, read, write, sha256
from revision.direct import paths, load_shape
from revision.direct_aux import DARoad
from angle_distill_v5 import GeometryData
from train_two_dataset_v3 import centre

GRID = np.arange(101, dtype=np.float64) / 100
SOURCES = ("revision/fusion_grid.py", "revision/direct.py", "revision/direct_aux.py",
           "scripts/predict_angle_student_v5.py", "scripts/train_shape_refiner_v2.py",
           "scripts/train_two_dataset_v3.py")


@torch.inference_mode()
def cache_errors(root, study, prior, seed, data):
    """Center each branch on identical valid pixels; cache its signed errors."""
    folder = root / "cache" / prior / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    selected = paths(study, prior, seed)
    fingerprints = {str(selected[m]): sha256(selected[m]) for m in ("angle", "real")}
    if (folder / "complete.json").exists():
        assert read(folder / "complete.json")["checkpoints"] == fingerprints
        return folder

    models = [load_shape(selected[m], prior) for m in ("angle", "real")]
    errors = np.lib.format.open_memmap(folder / "errors.npy", mode="w+",
        dtype="float32", shape=(2, len(data), 128, 128))
    counts = np.zeros(len(data), dtype="float32")
    parity = 0.
    start = 0
    for x, target, valid, _ in DataLoader(data, batch_size=16, shuffle=False):
        x, target, valid = x[:, :5].cuda(), target.cuda(), valid.cuda().float()
        a, b = [model(x) for model in models]
        ea, eb = centre(a, valid) - target, centre(b, valid) - target
        ea, eb = ea * valid, eb * valid
        if start == 0:
            for weight in (0., .25, .57, 1.):
                direct = (centre((1-weight)*a + weight*b, valid) - target) * valid
                cached = (1-weight)*ea + weight*eb
                difference = (direct-cached).abs().max().item()
                parity = max(parity, difference)
                assert difference < 1e-5
        end = start + len(x)
        errors[0, start:end] = ea.cpu().numpy()
        errors[1, start:end] = eb.cpu().numpy()
        counts[start:end] = valid.sum((1, 2)).cpu().numpy()
        start = end
        if start == len(data) or start % 320 == 0:
            print("CACHE", prior, seed, start, len(data), flush=True)
    assert start == len(data) and np.all(counts > 0)
    errors.flush()
    np.save(folder / "counts.npy", counts)
    write(folder / "complete.json", dict(checkpoints=fingerprints,
        observations=len(data), valid_pixels=int(counts.sum()),
        direct_vs_cached_error_max_difference_m=parity))
    del models, errors
    torch.cuda.empty_cache()
    return folder


@torch.inference_mode()
def sweep(folder):
    """Average pixels within each car, then average cars with equal weights."""
    errors = torch.from_numpy(np.load(folder / "errors.npy")).cuda()
    counts = torch.from_numpy(np.load(folder / "counts.npy")).cuda()
    vehicle_scores = np.empty((len(GRID), len(counts)), dtype="float32")
    for start in range(0, len(GRID), 4):
        weights = torch.tensor(GRID[start:start+4], dtype=torch.float32,
                               device="cuda")[:, None, None, None]
        mixed = (1-weights)*errors[0, None] + weights*errors[1, None]
        scores = mixed.abs().sum((-2, -1)) / counts[None]
        vehicle_scores[start:start+len(weights)] = scores.cpu().numpy()
    np.save(folder / "per_vehicle_grid_mae.npy", vehicle_scores)
    return vehicle_scores.mean(axis=1, dtype=np.float64)


def describe(curve, index):
    return dict(weight_real=float(GRID[index]), weight_main=float(1-GRID[index]),
        mean_shape_mae_m=float(curve[:, index].mean()),
        sample_sd_m=float(curve[:, index].std(ddof=1)),
        per_seed_shape_mae_m=curve[:, index].tolist())


def summarize(root, curves):
    results = {}
    for prior, curve in curves.items():
        best = int(np.argmin(curve.mean(axis=0)))
        results[prior] = dict(selected=describe(curve, best),
            main_only=describe(curve, 0), previous_weight=describe(curve, 25),
            real_only=describe(curve, 100),
            per_seed_optimum=[dict(seed=seed,
                weight_real=float(GRID[np.argmin(curve[i])]),
                shape_mae_m=float(curve[i].min())) for i, seed in enumerate(SEEDS)])
        # A single deployed coefficient is selected from the three-seed mean.
    common_curve = np.stack([curve.mean(axis=0) for curve in curves.values()]).mean(axis=0)
    best_common = int(np.argmin(common_curve))
    payload = dict(metric="Scene18 validation crop vehicle-equal centered shape MAE in metres",
        selection="one coefficient per prior, minimizing the mean over seeds 42/7/123",
        weights_real=GRID.tolist(), seeds=list(SEEDS), results=results,
        shared_weight_diagnostic=dict(weight_real=float(GRID[best_common]),
            mean_over_both_priors_m=float(common_curve[best_common])),
        test_data_used_for_selection=False, training_required=False)
    write(root / "selection.json", payload)
    with (root / "grid.csv").open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["prior", "weight_real", "weight_main", "mean_shape_mae_m",
                      "sample_sd_m", *[f"seed{s}_mae_m" for s in SEEDS]])
        for prior, curve in curves.items():
            for index, weight in enumerate(GRID):
                out.writerow([prior, f"{weight:.2f}", f"{1-weight:.2f}",
                    curve[:, index].mean(), curve[:, index].std(ddof=1), *curve[:, index]])
    lines = ["# 融合权重扫描", "",
        "融合形状为(1−η)s₀＋ηsR，η从0到1，间隔0.01，共101个候选。",
        "固定现有检查点，仅在Scene18的995个验证图块上选择；先在每车有效像素内平均，再对车辆及三个种子等权平均。",
        "不进行训练，不使用KITTI或Scene20选择权重。", "",
        "| 先验 | 仅主学生η=0 | 原权重η=0.25 | 最优η | 最优MAE | 仅真实适配学生η=1 |",
        "|---|---:|---:|---:|---:|---:|"]
    for prior, name in (("weak", "ResNet-18"), ("da", "DA Base")):
        row = results[prior]
        def cell(key):
            item = row[key]
            return f"{item['mean_shape_mae_m']:.6f}±{item['sample_sd_m']:.6f}"
        lines.append(f"| {name} | {cell('main_only')} | {cell('previous_weight')} | "
            f"{row['selected']['weight_real']:.2f} | {cell('selected')} | {cell('real_only')} |")
    lines += ["", "grid.csv包含全部202行候选统计与逐种子MAE；selection.json保存最优权重。",
        "这里的验证图块MAE与论文原图KITTI测试指标分开报告。", ""]
    (root / "README_中文.md").write_text("\n".join(lines), encoding="utf-8")
    print("SELECTED_WEIGHTS", json.dumps(payload["results"], ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--run-root", type=Path,
        default=Path("workspaces/fusion_grid_v19/runs/fusion_grid_v19"))
    args = parser.parse_args()
    root = args.run_root
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    snapshot = root / "source"
    snapshot.mkdir(exist_ok=True)
    for source in SOURCES:
        shutil.copyfile(source, snapshot / Path(source).name)
    write(root / "protocol.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
        split="Scene18 validation only", seeds=list(SEEDS),
        grid_start=0, grid_end=1, grid_step=.01, candidates=101,
        selection_metric="equal-vehicle mean centered shape MAE, then mean over seeds",
        checkpoint_selection="existing frozen best.pt; no retraining or reselection",
        evaluation_cudnn_tf32=False, study_root=str(args.study_root),
        source_hashes={p:sha256(p) for p in SOURCES},
        manifest_sha256=sha256("data/manifests/vehicles.csv")))
    curves = {}
    for prior in ("weak", "da"):
        data = GeometryData("val") if prior == "weak" else DARoad("val")
        assert len(data) == 995 and {r["scene"] for r in data.rows} == {"Scene18"}
        write(root / f"observations_{prior}.json", [{key:row[key]
            for key in ("scene", "frame", "track_id")} for row in data.rows])
        values = []
        for seed in SEEDS:
            folder = cache_errors(root, args.study_root, prior, seed, data)
            scores = sweep(folder)
            values.append(scores)
            print("SWEPT", prior, seed, "best", float(GRID[np.argmin(scores)]),
                  "MAE", float(scores.min()), flush=True)
        curves[prior] = np.stack(values)
        np.save(root / f"{prior}_curves.npy", curves[prior])
    summarize(root, curves)


if __name__ == "__main__":
    main()
