"""One discoverable command for raw-data preparation, training and paper tables."""

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from reproduction.workspace import REPO, initialize, read

# Commands run as separate processes, so module-level historical settings never leak.
STAGES = {
    "weak-prior": [("scripts/train_depth_baseline.py",),
                   ("scripts/cache_depth_predictions.py",), ("scripts/cache_vehicle_rois.py",)],
    "weak-teachers": [("reproduction/tasks.py", "weak_teachers")],
    "weak-students": [("reproduction/tasks.py", "weak_students")],
    "real-cache": [("reproduction/tasks.py", "raw_realcar"),
                   ("reproduction/tasks.py", "real_geometry")],
    "real-reproject-weak": [("scripts/prepare_reprojected_real_v12.py",)],
    "weak-real": [("reproduction/tasks.py", "weak_real"),
                  ("scripts/export_fusion_v12.py", "--seeds", "42", "7", "123", "--sources", "real")],
    "kitti": [("reproduction/tasks.py", "prepare_kitti")],
    "da-setup": [("scripts/setup_depth_anything_v14.py",)],
    "da-cache": [("scripts/prepare_depth_anything_v14.py",)],
    "real-reproject-da": [("scripts/prepare_reprojected_real_v12.py",
                           "--depth-model", "dav2-base", "--run-root",
                           "runs/depth_anything_v14/real_preparation",
                           "--data-root", "data/depth_anything_v14/real")],
    "da-train": [("scripts/train_strong_prior_v14.py",)],
    "kitti-priors": [("reproduction/tasks.py", "kitti_priors")],
    "da-evaluate": [("scripts/evaluate_strong_prior_v14.py",),
                    ("scripts/evaluate_dense_strong_v14.py",)],
    "weak-evaluate": [("scripts/consolidate_paper_experiments.py", "all")],
    "tables": [("scripts/collect_concise_paper_tables.py",)],
    "revision": [("revision/run.py",)],
    "residual": [("-m", "revision.residual"), ("-m", "revision.residual_evidence"),
                 ("-m", "revision.qualitative", "--refiner-root", "runs/residual_v17/weak")],
    "direct-prepare": [("-m", "revision.direct_prepare")],
    "direct": [("-m", "revision.direct", "--stage", "core"),
               ("-m", "revision.direct_aux"), ("-m", "revision.direct_score"),
               ("-m", "revision.direct_report"), ("-m", "revision.tables"),
               ("-m", "revision.qualitative", "--run-root", "runs/direct_v18",
                "--study-root", "runs/direct_v18")],
    "selected-fusion": [("-m", "revision.fusion_grid", "--run-root", "runs/fusion_grid_v19"),
                        ("-m", "revision.fusion_grid_test", "--run-root", "runs/fusion_grid_v19"),
                        ("-m", "revision.selected_fusion"), ("-m", "revision.tables"),
                        ("-m", "revision.qualitative", "--run-root", "runs/selected_fusion_v20",
                         "--study-root", "runs/direct_v18", "--fusion-selection", "runs/fusion_grid_v19/selection.json")],
    "standard-metrics": [("-m", "revision.standard_evaluation"), ("-m", "revision.tables")],
}


def doctor():
    packages = ["torch", "torchvision", "numpy", "Pillow", "scipy",
                "matplotlib", "requests", "opencv-python-headless"]
    missing = []
    print("Python:", sys.version.split()[0])
    for name in packages:
        try:
            print(f"  {name}: {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    if missing:
        raise SystemExit("Install requirements.txt; missing: " + ", ".join(missing))
    import torch
    print("CUDA:", torch.cuda.is_available(), "runtime:", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("Training stages require CUDA. Table replay and CPU inference remain available.")


def tables(source, output, revision=False):
    if revision:
        revised_tables(source, output)
        return
    data = read(Path(source) / "runs/paper_consolidation/paper_tables.json")
    labels = {"base": "Prior", "direct": "Direct", "student0": "T0 distillation",
              "student_angle": "Talpha distillation", "real": "Talpha + 3DRealCar"}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for base, splits in data["results"].items():
        print("\n" + base)
        print("Method | Scene20 abs | Scene20 shape | KITTI abs | KITTI shape")
        for kind, label in labels.items():
            numbers = [splits[split][kind][key] for split in ("dense", "kitti")
                       for key in ("absolute_mae_m", "shape_mae_m")]
            rows.append([base, label] + numbers)
            print(label + " | " + " | ".join(f"{n:.4f}" for n in numbers))
    with (output / "paper_tables.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prior", "method", "Scene20_abs_m", "Scene20_shape_m",
                         "KITTI_abs_m", "KITTI_shape_m"])
        writer.writerows(rows)


def revised_tables(source, output):
    current = Path(source) / "runs/standard_metrics_v21/paper_tables.json"
    if not current.exists():
        current = Path(source) / "runs/selected_fusion_v20/paper_tables.json"
    if not current.exists():
        current = Path(source) / "runs/direct_v18/paper_tables.json"
    if not current.exists():
        current = Path(source) / "runs/residual_v17/paper_tables.json"
    if not current.exists():
        current = Path(source) / "runs/review_v16/paper_tables.json"
    data = read(current if current.exists() else Path(source) / "runs/revision_v15/paper_tables.json")
    labels = {"base": "Prior", "direct": "Direct", "student0": "Angle-free teacher KD",
              "angle": "Angle teacher KD", "real": "Angle + real"}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for prior in ("weak", "da"):
        columns = ("abs_rel", "rmse_m", "delta1", "shape_mae_m") if "full_image" in data else (
            "absolute_mae_m", "shape_mae_m", "mean_depth_mae_m")
        print("\n" + prior + " | vehicle-region KITTI | " + " | ".join(columns))
        for method, label in labels.items():
            metrics = data["results"][prior]["kitti_pred"][method]
            cells = []
            for key in ("absolute_mae_m", "shape_mae_m", "mean_depth_mae_m"):
                value = metrics[key]
                rows.append([prior, method, key, value["mean"], value["sample_sd"]])
            for key in columns:
                value = metrics[key]
                digits = 5 if key in ("abs_rel", "delta1") else 4
                cells.append(f"{value['mean']:.{digits}f}" +
                             (f" +/- {value['sample_sd']:.{digits}f}" if value["sample_sd"] is not None else ""))
            print(label + " | " + " | ".join(cells))
    with (output / "audited_kitti_tables.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prior", "method", "metric", "mean_m", "sample_sd_m"])
        writer.writerows(rows)
    if "full_image" in data:
        import shutil
        for name in ("vehicle_metrics.csv", "full_image_metrics.csv", "per_seed_metrics.csv"):
            shutil.copyfile(current.parent / name, output / name)
        print("\nFull image | prior/final only | abs_rel | rmse_m | delta1")
        for prior in ("weak", "da"):
            for method in ("base", "real"):
                metrics = data["full_image"][prior][method]
                print(prior + " " + method + " | " + " | ".join(f"{metrics[k]['mean']:.4f}" for k in ("abs_rel","rmse_m","delta1")))
        print("Current vehicle ablations and final-only full-image metrics exported with explicit units.")


def run(stages, workspace, dry_run):
    workspace = Path(workspace).resolve()
    if not (workspace / "reproduction-workspace.json").exists():
        raise SystemExit("Run 'python reproduce.py init --workspace ...' first.")
    for stage in stages:
        for command in STAGES[stage]:
            print(f"[{stage}]", sys.executable, *command, flush=True)
            if not dry_run:
                subprocess.run([sys.executable, *command], cwd=workspace, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("list")
    init = sub.add_parser("init")
    init.add_argument("--workspace", required=True)
    training = sub.add_parser("run")
    training.add_argument("stages", nargs="+", choices=list(STAGES) + ["all", "current"])
    training.add_argument("--workspace", required=True)
    training.add_argument("--dry-run", action="store_true")
    for kind in ("vkitti", "realcar", "kitti"):
        download = sub.add_parser("prepare-" + kind)
        download.add_argument("--workspace", required=True)
        if kind == "realcar":
            download.add_argument("--hq200", required=True, type=Path)
        else:
            download.add_argument("--archives", type=Path,
                                  required=kind == "vkitti")
        if kind == "kitti":
            download.add_argument("--revision", action="store_true", help="Prepare the audited new cohort")
    replay = sub.add_parser("tables")
    replay.add_argument("--workspace", type=Path)
    replay.add_argument("--output", type=Path, default=Path("artifacts/tables"))
    replay.add_argument("--revision", action="store_true", help="Export the audited, revised paper tables")
    inference = sub.add_parser("infer")
    inference.add_argument("--workspace", type=Path, default=REPO)
    inference.add_argument("--weights", type=Path,
                           help="Extracted Release bundle; no training workspace is needed")
    inference.add_argument("--prior", choices=["resnet18", "da"], required=True)
    inference.add_argument("--image", type=Path, required=True)
    inference.add_argument("--output", type=Path, default=Path("artifacts/inference"))
    inference.add_argument("--seed", type=int, choices=[42, 7, 123], default=42)
    inference.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    inference.add_argument("--fusion-weight", type=float,
                           help="Real-adapted student weight; default: current paper setting")
    args = parser.parse_args()
    if args.command == "doctor":
        doctor()
    elif args.command == "list":
        for name, commands in STAGES.items():
            print(name, "->", "; ".join(" ".join(c) for c in commands))
    elif args.command == "init":
        print(initialize(args.workspace))
    elif args.command == "run":
        stages = list(STAGES) if args.stages == ["all"] else args.stages
        if stages == ["current"]:
            stages = ["weak-prior", "weak-teachers", "weak-students", "real-cache",
                      "real-reproject-weak", "weak-real", "da-setup", "da-cache",
                      "real-reproject-da", "direct-prepare", "direct", "selected-fusion", "standard-metrics"]
        run(stages, args.workspace, args.dry_run)
    elif args.command == "tables":
        tables(args.workspace.resolve() if args.workspace else REPO, args.output, args.revision)
    elif args.command == "infer":
        command = [sys.executable, str(REPO / "reproduction/predict.py"),
                   "--prior", args.prior, "--image", str(args.image.resolve()),
                   "--output", str(args.output.resolve()), "--seed", str(args.seed),
                   "--device", args.device]
        if args.fusion_weight is not None:
            command += ["--fusion-weight", str(args.fusion_weight)]
        if args.weights is not None:
            command += ["--weights", str(args.weights.resolve())]
        subprocess.run(command, cwd=args.workspace.resolve(), check=True)
    else:
        import os
        from reproduction import downloads
        workspace = Path(args.workspace).resolve()
        archive = args.hq200.resolve() if hasattr(args, "hq200") else (
            args.archives.resolve() if args.archives else None)
        if not (workspace / "reproduction-workspace.json").exists():
            raise SystemExit("Initialize the workspace first.")
        previous = Path.cwd()
        try:
            os.chdir(workspace)
            if args.command == "prepare-kitti" and args.revision:
                from revision.prepare import fetch
                fetch(archive)
            else:
                {"prepare-vkitti": downloads.vkitti,
                 "prepare-realcar": downloads.realcar,
                 "prepare-kitti": downloads.kitti}[args.command](archive)
        finally:
            os.chdir(previous)
