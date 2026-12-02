"""Matched residual refinement on the two frozen priors, in a separate workspace."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from revision.common import ROOT, RUN as REFERENCE, SEEDS, read, write, sha256
from revision import evaluate
from revision.train import CachedReal
from revision.summarize import METRICS, identity, paired

CORE = ("base", "direct", "student0", "angle")
KINDS = dict(direct="direct", student0="studentB", angle="studentD",
             real="aux_real", aux_none="aux_none", aux_road="aux_vkitti",
             raw="aux_raw", real_no_angle="aux_no_angle")
SOURCES = ["scripts/train_strong_prior_v14.py", "scripts/train_shape_refiner_v2.py",
           "scripts/angle_distill_v5.py", "scripts/train_feature_distill_v5.py",
           "scripts/height_aligned_real_v11.py", "revision/residual.py",
           "revision/evaluate.py", "revision/summarize.py"]


def configure(root):
    import height_aligned_real_v11 as height
    import train_strong_prior_v14 as recipe
    recipe.ROOT = root
    recipe.model_path = lambda kind, seed: root / f"{kind}_seed{seed}"
    recipe.RoadData = height.RoadData
    recipe.RealData = lambda: CachedReal("weak")
    height.RUN = root / "controls_setup"
    return recipe


def paths(root, prior, seed):
    if prior == "weak":
        return {name: root / "weak" / f"{kind}_seed{seed}/best.pt" for name, kind in KINDS.items()}
    return evaluate.checkpoints("da", seed)


def load_residual(path, prior):
    return evaluate.load(path, "da")


def preflight(root):
    import height_aligned_real_v11 as height
    import train_strong_prior_v14 as recipe
    original_data = recipe.RoadData
    comparisons = []
    for split in ("train", "val"):
        weak, da = height.RoadData(split), original_data(split)
        assert len(weak) == len(da)
        for index in (0, len(weak)//2, len(weak)-1):
            x, z, v, _ = weak[index]
            y, target, valid, _ = da[index]
            assert torch.equal(x[:3], y[:3]) and torch.equal(x[4:], y[4:])
            assert torch.equal(z, target) and torch.equal(v, valid)
        comparisons.append(dict(split=split, observations=len(weak), aligned_indices=True))
    recipe.seed_all(42)
    model = recipe.ResidualShapeNet().cuda()
    x, z, v, _ = weak[0]
    x, z, v = x[None].cuda(), z[None].cuda(), v[None].cuda()
    prior_shape = recipe.centre(x[:, 3]*80, x[:, 4])
    result = model.shape_forward(x)
    assert torch.allclose(result, prior_shape, atol=1e-5)
    loss = recipe.geometry_loss(result, z, v)
    loss.backward()
    gradient = model.output.weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    write(root / "preflight.json", dict(datasets=comparisons,
        zero_residual_max_difference_m=float((result-prior_shape).abs().max()),
        nonzero_finite_output_gradient=True, input_channels=7, deployed_channels=5))
    del model
    torch.cuda.empty_cache()


def seal(root):
    file = root / "protocol.json"
    if file.exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    source.mkdir(exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(name, source / Path(name).name)
    annotations = ["data/manifests/frames.csv", "data/manifests/vehicles.csv",
                   str(REFERENCE / "kitti/vehicles.json"), str(REFERENCE / "scene20/vehicles.json")]
    reused = {str(path): sha256(path) for seed in SEEDS
              for path in paths(root, "da", seed).values()}
    write(file, dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Both priors use centered additive residual shape; fresh weak teachers and matched students",
        seeds=list(SEEDS), epochs=15, primary_batch=16, auxiliary_batch=8,
        primary_lr=.0003, auxiliary_head_lr=.0001, scheduler="cosine, 15 epochs",
        teacher_initialization="identical random weights per seed; zero output convolution",
        student_initialization="new angle-free teacher of the same seed",
        checkpoint_selection="Scene18 minimum including epoch0", fusion=.25, shared_distance=False,
        training_cudnn_tf32=True, evaluation_cudnn_tf32=False,
        comparison_scope="Unified DA training recipe; old weak direct-shape results are historical diagnostics, not a parameterization-only ablation",
        inputs={name: sha256(name) for name in annotations},
        source_hashes={name: sha256(name) for name in SOURCES},
        fixed_prior_sha256=sha256("runs/depth_baseline_v1/best.pt"),
        reused_DA_checkpoints=reused,
        no_test_tuning=True, datasets_and_reference_pixels_changed=False))


def train_core(root):
    recipe = configure(root / "weak")
    torch.backends.cudnn.allow_tf32 = True
    for seed in SEEDS:
        for kind in ("teacherB", "teacherD", "direct", "studentB", "studentD"):
            started = time.monotonic()
            recipe.train(kind, seed, prior_name="Frozen ImageNet-initialized ResNet-18 depth prior")
            write(root / "progress.json", dict(phase="core_training", seed=seed, kind=kind,
                  elapsed_seconds=time.monotonic()-started))
    write(root / "core_checkpoint_hashes.json", {str(path):sha256(path)
          for seed in SEEDS for path in (root / "weak").glob(f"*_seed{seed}/best.pt")})


def train_auxiliary(root):
    import height_aligned_real_v11 as height
    recipe = configure(root / "weak")
    height.prepare()
    torch.backends.cudnn.allow_tf32 = True
    for seed in SEEDS:
        for kind in ("aux_none", "aux_vkitti", "aux_raw", "aux_no_angle", "aux_real"):
            data = CachedReal("weak", raw=kind == "aux_raw") if kind in ("aux_raw", "aux_no_angle", "aux_real") else None
            recipe.train(kind, seed, auxiliary_data=data,
                         teacher_mode="B" if kind == "aux_no_angle" else "D",
                         angle_supervision=kind != "aux_no_angle",
                         prior_name="Frozen ImageNet-initialized ResNet-18 depth prior")
            write(root / "progress.json", dict(phase="auxiliary_training", seed=seed, kind=kind))
    write(root / "all_checkpoint_hashes.json", {str(path):sha256(path)
          for path in (root / "weak").glob("*_seed*/best.pt")})


def score(root, methods):
    torch.backends.cudnn.allow_tf32 = False
    for split, source in (("kitti", "pred"), ("scene20", "pred"), ("scene20", "gt")):
        selected = methods if split == "kitti" else [name for name in methods if name in evaluate.MAIN]
        evaluate.score("weak", split, source, selected, output_root=root,
                       checkpoint_provider=lambda prior, seed: paths(root, prior, seed),
                       model_loader=load_residual)
        condition = f"{split}_{source}"
        for method in selected:
            names = ["base.json"] if method == "base" else [f"{method}_seed{seed}.json" for seed in SEEDS]
            for name in names:
                parent = Path("runs/review_v16") if condition == "kitti_pred" and method == "real_no_angle" else REFERENCE
                original = parent / f"evaluation/da/{condition}/{name}"
                target = root / f"evaluation/da/{condition}/{name}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)


def report(root, phase, *, parameterization=None, title="残差参数化", description=None, fusion=.25):
    methods = CORE if phase == "core" else evaluate.ALL
    mapping = {r["frame"]: r["drive"] for r in read(REFERENCE / "kitti_mapping_audit.json")["new_rows"]}
    results, comparisons, sources, records = {}, {}, {}, {}
    for prior in ("weak", "da"):
        results[prior], comparisons[prior] = {}, {}
        for condition in ("kitti_pred", "scene20_pred", "scene20_gt"):
            results[prior][condition], records[prior, condition] = {}, {}
            selected = methods if condition == "kitti_pred" else [m for m in methods if m in evaluate.MAIN]
            reference = None
            for method in selected:
                files = [root / f"evaluation/{prior}/{condition}/base.json"] if method == "base" else [root / f"evaluation/{prior}/{condition}/{method}_seed{seed}.json" for seed in SEEDS]
                values = [read(path) for path in files]
                for path, rows in zip(files, values):
                    sources[str(path)] = sha256(path)
                    if reference is None:
                        reference = identity(rows)
                    assert identity(rows) == reference
                records[prior, condition][method] = values
                item = dict(observations=len(values[0]), images=len({r["frame"] for r in values[0]}),
                            reference_pixels=sum(r["reference_pixels"] for r in values[0]),
                            seeds=1 if method == "base" else list(SEEDS))
                for metric in METRICS:
                    estimates = [float(np.mean([r[metric] for r in rows])) for rows in values]
                    item[metric] = dict(mean=float(np.mean(estimates)),
                                        sample_sd=float(np.std(estimates, ddof=1)) if len(estimates)>1 else None,
                                        per_seed=estimates)
                if method != "base":
                    item["mask_mean_audit"] = dict(
                        max_abs_shift_before_clip_m=max(abs(r["full_mask_mean_shift_before_clip_m"]) for rows in values for r in rows),
                        max_abs_shift_after_clip_m=max(abs(r["full_mask_mean_shift_after_clip_m"]) for rows in values for r in rows),
                        mean_abs_shift_after_clip_m=float(np.mean([abs(r["full_mask_mean_shift_after_clip_m"]) for rows in values for r in rows])),
                        clipped_pixels=sum(r["clipped_mask_pixels"] for rows in values for r in rows))
                results[prior][condition][method] = item
            rows = values[0]
            groups = [mapping[r["frame"]] if condition == "kitti_pred" else str(int(r["frame"])//20) for r in rows]
            pairs = [("direct", "angle"), ("student0", "angle")]
            if "real" in selected:
                pairs.append(("angle", "real"))
                if condition == "kitti_pred":
                    pairs += [(m, "real") for m in ("aux_none", "aux_road", "raw", "real_no_angle")]
            comparisons[prior][condition] = {a+"_to_"+b: paired(records[prior, condition][a], records[prior, condition][b], groups) for a,b in pairs}
    payload = dict(schema_version=3, results=results, comparisons=comparisons, sources=sources,
                   seeds=list(SEEDS), metrics=list(METRICS), fusion=fusion, shared_distance=False,
                   parameterization=parameterization or "centered(prior)+centered(raw residual) for both priors",
                   protocol_sha256=sha256(root / "protocol.json"), phase=phase)
    write(root / ("core_report.json" if phase == "core" else "paper_tables.json"), payload)
    lines = ["# "+title+"："+("核心配对结果" if phase == "core" else "完整结果"), "",
             description or "两条路线均输出残差；固定基础深度、掩码、参考像素、融合比例及Scene18检查点选择。", "",
             "| 方法 | ResNet-18形状MAE/m | DA形状MAE/m |", "|---|---:|---:|"]
    for method in methods:
        cells = []
        for prior in ("weak", "da"):
            value = results[prior]["kitti_pred"][method]["shape_mae_m"]
            cells.append(f"{value['mean']:.4f}"+(f"±{value['sample_sd']:.4f}" if value["sample_sd"] is not None else ""))
        lines.append("| "+method+" | "+" | ".join(cells)+" |")
    for prior in ("weak", "da"):
        for pair in ("direct_to_angle", "student0_to_angle"):
            value = comparisons[prior]["kitti_pred"][pair]
            lines += ["", f"{prior} {pair}: 差值{value['difference_m']:.6f}米，配对种子95%区间{value['seed_paired_t_interval_95_m']}。"]
    (root / ("core_report_中文.md" if phase == "core" else "实验报告_中文.md")).write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("PHASE_COMPLETE", phase, {p:results[p]["kitti_pred"]["angle"]["shape_mae_m"] for p in results}, flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/residual_v17"))
    parser.add_argument("--stage", choices=("preflight", "core", "auxiliary", "all"), default="all")
    args = parser.parse_args()
    root = args.run_root
    torch.set_num_threads(4)
    seal(root)
    if args.stage in ("preflight", "core", "all"):
        preflight(root)
    if args.stage in ("core", "all"):
        train_core(root)
        score(root, list(CORE))
        report(root, "core")
    if args.stage in ("auxiliary", "all"):
        train_auxiliary(root)
        score(root, list(evaluate.ALL))
        report(root, "all")


if __name__ == "__main__":
    main()
