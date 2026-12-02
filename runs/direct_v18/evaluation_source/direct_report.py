"""Summaries and portable publication for the matched direct-shape study."""

import argparse
import csv
from pathlib import Path
import shutil

import numpy as np
import torch

from revision.common import SEEDS, read, write, sha256
from revision.residual import report
from revision.summarize import METRICS, paired


def teachers(root):
    result = {}
    for prior in ("weak", "da"):
        result[prior] = {}
        for mode in ("B", "D"):
            values = []
            for seed in SEEDS:
                base = Path("runs/angle_distill_v5") if prior == "weak" else root / "da"
                folder = base / f"teacher_{mode}_seed{seed}"
                path = folder / "best.pt"
                state = torch.load(path, map_location="cpu", weights_only=False)
                values.append(dict(seed=seed, epoch=state["epoch"],
                    shape_mae_m=state["validation_shape_mae_m"], checkpoint_sha256=sha256(path)))
            scores = [v["shape_mae_m"] for v in values]
            result[prior][mode] = dict(per_seed=values, mean=float(np.mean(scores)),
                                       sample_sd=float(np.std(scores, ddof=1)))
    write(root / "teacher_evidence.json", dict(teachers=result,
        metric="Scene18 validation crop shape MAE, metres; separate from native KITTI metrics"))
    return result


def summarize(root, phase):
    data = report(root, phase, parameterization="centered(raw shape) for both priors",
        title="直接形状", description="两条路线均直接预测车辆形状，采用相同的核心训练方案；固定基础先验、评价掩码与参考像素。")
    teacher_values = teachers(root)
    if phase == "all":
        for prior in ("weak", "da"):
            comparison = {}
            for method in ("direct", "student0", "angle", "real"):
                gt = [read(root / f"evaluation/{prior}/scene20_gt/{method}_seed{seed}.json") for seed in SEEDS]
                pred = [read(root / f"evaluation/{prior}/scene20_pred/{method}_seed{seed}.json") for seed in SEEDS]
                groups = [str(int(row["frame"])//20) for row in gt[0]]
                comparison[method] = paired(gt, pred, groups)
            data["comparisons"][prior]["mask_source_gt_to_pred"] = comparison
        write(root / "paper_tables.json", data)
    with (root / f"{'core_' if phase == 'core' else ''}per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        output = csv.writer(stream)
        output.writerow(["prior", "condition", "method", "seed", *METRICS])
        for prior, conditions in data["results"].items():
            for condition, methods in conditions.items():
                for method, item in methods.items():
                    if method != "base":
                        for index, seed in enumerate(SEEDS):
                            output.writerow([prior, condition, method, seed,
                                *[item[metric]["per_seed"][index] for metric in METRICS]])
    if phase == "all":
        from revision.residual_evidence import chinese_report
        chinese_report(root, data, teacher_values)
        path = root / "README_中文.md"
        text = path.read_text(encoding="utf-8")
        text = text.replace("统一残差参数化实验", "统一直接形状实验")
        text = text.replace("两条路线均预测先验深度上的中心化残差。", "两条路线均直接预测中心化车辆深度形状。")
        text = text.replace("ResNet-18路线重新训练三种子教师、学生和辅助分支，共30个模型；DA路线复用既有残差检查点。",
            "ResNet-18复用原有直接形状检查点；DA补训三种子教师、学生和辅助分支，共30个模型。")
        text = text.replace("本轮采用两条路线共用的训练实现，包括余弦学习率；与历史弱基线结果的变化包含训练方案差异。",
            "核心教师与学生采用恒定学习率0.0003训练15轮；真实数据辅助阶段采用15轮余弦衰减。配置选择依据Scene18验证。")
        path.write_text(text, encoding="utf-8")
    return data


def publish(root, target):
    root, target = root.resolve(), target.resolve()
    assert root != target and not target.is_relative_to(root)
    shutil.copytree(root, target, dirs_exist_ok=True)

    def location(path):
        path = Path(path).resolve()
        if path.is_relative_to(root):
            path = target / path.relative_to(root)
        return path.relative_to(Path.cwd()).as_posix()

    for name in ("core_report.json", "paper_tables.json"):
        if not (target / name).exists():
            continue
        data = read(target / name)
        data["workspace_record_sha256"] = sha256(root / name)
        data["sources"] = {location(p):value for p,value in data["sources"].items()}
        assert all(sha256(p) == value for p,value in data["sources"].items())
        write(target / name, data)
    for path in target.glob("evaluation/da/*/sources_seed*.json"):
        write(path, {location(p):value for p,value in read(path).items()})
    if (target / "auxiliary_index.json").exists():
        write(target / "auxiliary_index.json", {seed:{m:location(p) for m,p in methods.items()}
              for seed,methods in read(target / "auxiliary_index.json").items()})
    print("PUBLISHED_DIRECT_STUDY", target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--phase", choices=("core", "all"), default="all")
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    summarize(args.run_root, args.phase)
    if args.publish:
        publish(args.run_root, args.publish)


if __name__ == "__main__":
    main()
