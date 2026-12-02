"""Apply validation-selected fusion weights to the complete matched paper study."""

import argparse
import csv
from pathlib import Path
import shutil

import torch

from revision.common import SEEDS, read, write, sha256
from revision import evaluate
from revision.direct import paths, load_shape
from revision.residual import report
from revision.summarize import METRICS, paired

SOURCES = ("revision/selected_fusion.py", "revision/evaluate.py",
           "revision/residual.py", "revision/summarize.py")


def prepare(root, study, grid):
    root.mkdir(parents=True, exist_ok=True)
    selection = read(grid / "selection.json")
    weights = {p:selection["results"][p]["selected"]["weight_real"] for p in ("weak", "da")}
    if not (root / "protocol.json").exists():
        folder = root / "source"
        folder.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, folder / Path(source).name)
        write(root / "protocol.json", dict(selection_split="Scene18 validation only",
            selection_sha256=sha256(grid / "selection.json"), fusion_weights_real=weights,
            grid_step=.01, grid_candidates=101, seeds=list(SEEDS), training_required=False,
            controls="same selected coefficient within each prior for all auxiliary arms",
            source_hashes={p:sha256(p) for p in SOURCES},
            checkpoints={str(file):sha256(file) for prior in ("weak", "da")
                         for seed in SEEDS for file in paths(study, prior, seed).values()}))
    else:
        assert read(root / "protocol.json")["selection_sha256"] == sha256(grid / "selection.json")
    for prior in ("weak", "da"):
        for condition in ("kitti_pred", "scene20_pred", "scene20_gt"):
            destination = root / f"evaluation/{prior}/{condition}"
            destination.mkdir(parents=True, exist_ok=True)
            for method in ("base", "direct", "student0", "angle"):
                names = ["base.json"] if method == "base" else [f"{method}_seed{s}.json" for s in SEEDS]
                for name in names:
                    target = destination / name
                    if not target.exists():
                        shutil.copyfile(study / f"evaluation/{prior}/{condition}/{name}", target)
            if condition == "kitti_pred":
                for seed in SEEDS:
                    target = destination / f"real_seed{seed}.json"
                    if not target.exists():
                        shutil.copyfile(grid / f"evaluation/{prior}/kitti_pred/selected_seed{seed}.json", target)
    return weights


def evaluate_all(root, study, weights):
    for prior in ("weak", "da"):
        for split, source in (("kitti", "pred"), ("scene20", "pred"), ("scene20", "gt")):
            methods = list(evaluate.ALL if split == "kitti" else evaluate.MAIN)
            evaluate.score(prior, split, source, methods, output_root=root,
                checkpoint_provider=lambda p, s:paths(study, p, s), model_loader=load_shape,
                fusion_weight=weights[prior])
            write(root / "progress.json", dict(prior=prior, split=split, masks=source))


def summarize(root, study, grid, weights):
    data = report(root, "all", parameterization="centered(raw shape) for both priors",
        title="验证集选择融合权重", fusion=weights,
        description="保持已训练模型与评价像素固定；每条先验的全部辅助组共用验证集选定的融合权重。")
    data["fusion_weights_real"] = weights
    data["selection_sha256"] = sha256(grid / "selection.json")
    for prior in ("weak", "da"):
        pairs = {}
        for method in ("direct", "student0", "angle", "real"):
            gt = [read(root / f"evaluation/{prior}/scene20_gt/{method}_seed{s}.json") for s in SEEDS]
            pred = [read(root / f"evaluation/{prior}/scene20_pred/{method}_seed{s}.json") for s in SEEDS]
            groups = [str(int(row["frame"])//20) for row in gt[0]]
            pairs[method] = paired(gt, pred, groups)
        data["comparisons"][prior]["mask_source_gt_to_pred"] = pairs
    write(root / "paper_tables.json", data)
    for name in ("teacher_evidence.json",):
        shutil.copyfile(study / name, root / name)
    for filename, per_seed in (("paper_tables.csv", False), ("per_seed_metrics.csv", True)):
        with (root / filename).open("w", newline="", encoding="utf-8") as stream:
            out = csv.writer(stream)
            out.writerow(["prior", "condition", "method", "seed", *METRICS] if per_seed else
                         ["prior", "condition", "method", "metric", "mean_m", "sample_sd_m"])
            for prior, conditions in data["results"].items():
                for condition, methods in conditions.items():
                    for method, item in methods.items():
                        if per_seed:
                            if method != "base":
                                for index, seed in enumerate(SEEDS):
                                    out.writerow([prior, condition, method, seed,
                                        *[item[m]["per_seed"][index] for m in METRICS]])
                        else:
                            for metric in METRICS:
                                out.writerow([prior, condition, method, metric,
                                    item[metric]["mean"], item[metric]["sample_sd"]])
    print("SELECTED_FUSION_STUDY_COMPLETE", weights, flush=True)


def publish(root, target):
    root, target = root.resolve(), target.resolve()
    shutil.copytree(root, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.npy", "*.npz", "*.pt", "__pycache__"))
    data = read(target / "paper_tables.json")
    data["workspace_record_sha256"] = sha256(root / "paper_tables.json")
    def location(path):
        path = Path(path).resolve()
        if path.is_relative_to(root):
            path = target / path.relative_to(root)
        return path.relative_to(Path.cwd()).as_posix()
    data["sources"] = {location(p):value for p,value in data["sources"].items()}
    assert all(sha256(p)==value for p,value in data["sources"].items())
    write(target / "paper_tables.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--grid-root", type=Path, default=Path("runs/fusion_grid_v19"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/selected_fusion_v20"))
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    weights = prepare(args.run_root, args.study_root, args.grid_root)
    evaluate_all(args.run_root, args.study_root, weights)
    summarize(args.run_root, args.study_root, args.grid_root, weights)
    if args.publish:
        publish(args.run_root, args.publish)


if __name__ == "__main__":
    main()
