"""Export residual-study evidence and publish a portable copy of a finished run."""

import argparse
import csv
from pathlib import Path
import shutil

import numpy as np
import torch

from revision.common import SEEDS, read, write, sha256
from revision.summarize import METRICS, paired


def chinese_report(root, record, teachers):
    names = dict(base="基础深度", direct="直接监督", student0="无角度教师蒸馏",
                 angle="角度教师蒸馏", real="角度+真实重投影", aux_none="仅主道路朝向头",
                 aux_road="额外道路形状", raw="原始扫描", real_no_angle="去角监督+真实重投影")
    lines = ["# 统一残差参数化实验", "",
        "两条路线均预测先验深度上的中心化残差。整图深度主干、分割器、数据划分、评价车辆及参考像素保持固定。",
        "ResNet-18路线重新训练三种子教师、学生和辅助分支，共30个模型；DA路线复用既有残差检查点。",
        "推理只输入RGB、基础深度与车辆掩码，两个学生按0.75/0.25融合，主比较不使用共享距离修正。", "",
        "## KITTI结果", "",
        "540个车辆观测、228张图像、253947个激光参考点；按车辆等权平均，报告三种子均值±样本标准差。", "",
        "| 方法 | ResNet-18形状MAE/m | DA形状MAE/m |", "|---|---:|---:|"]
    for method, name in names.items():
        cells = []
        for prior in ("weak", "da"):
            value = record["results"][prior]["kitti_pred"][method]["shape_mae_m"]
            cells.append(f"{value['mean']:.4f}" +
                         (f"±{value['sample_sd']:.4f}" if value["sample_sd"] is not None else ""))
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines += ["", "## 配对比较", "",
        "差值为后一方法减前一方法，负数表示形状误差下降。区间由三个配对种子计算。", "",
        "| 先验 | 比较 | 差值/m | 配对种子95%区间/m | 改善种子数 |", "|---|---|---:|---|---:|"]
    for prior, label in (("weak", "ResNet-18"), ("da", "DA")):
        for pair in ("direct_to_angle", "student0_to_angle", "angle_to_real", "real_no_angle_to_real"):
            value = record["comparisons"][prior]["kitti_pred"][pair]
            a, b = pair.split("_to_")
            low, high = value["seed_paired_t_interval_95_m"]
            lines.append(f"| {label} | {names[a]}→{names[b]} | {value['difference_m']:.6f} | "
                         f"[{low:.6f}, {high:.6f}] | {value['improved_seeds']}/3 |")
    lines += ["", "## 教师验证", "",
        "教师指标来自995个Scene18验证图块，与原分辨率KITTI指标分开报告。", ""]
    for prior, label in (("weak", "ResNet-18"), ("da", "DA")):
        values = teachers[prior]
        lines.append(f"- {label}：无角度教师{values['B']['mean']:.4f}±{values['B']['sample_sd']:.4f}米；"
                     f"角度教师{values['D']['mean']:.4f}±{values['D']['sample_sd']:.4f}米。")
    lines += ["", "全部三类MAE见paper_tables.csv，逐种子结果见per_seed_metrics.csv，"
        "逐车辆结果位于evaluation。完整均值约束、配对bootstrap区间及检查点哈希见JSON记录。",
        "本轮采用两条路线共用的训练实现，包括余弦学习率；与历史弱基线结果的变化包含训练方案差异。", ""]
    (root / "README_中文.md").write_text("\n".join(lines), encoding="utf-8")


def evidence(root):
    protocol = read(root / "protocol.json")
    for source, expected in protocol["source_hashes"].items():
        assert sha256(source) == expected, f"Training source changed: {source}"
    for source, expected in protocol["inputs"].items():
        assert sha256(source) == expected, f"Fixed annotation changed: {source}"
    assert sha256("runs/depth_baseline_v1/best.pt") == protocol["fixed_prior_sha256"]
    for source, expected in protocol["reused_DA_checkpoints"].items():
        assert sha256(source) == expected, f"Reused checkpoint changed: {source}"

    teachers = {}
    for prior in ("weak", "da"):
        teachers[prior] = {}
        for mode in ("B", "D"):
            values = []
            for seed in SEEDS:
                folder = ((root / "weak") if prior == "weak" else
                          Path("runs/depth_anything_v14/strong_prior")) / f"teacher{mode}_seed{seed}"
                checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
                values.append(dict(seed=seed, epoch=checkpoint["epoch"],
                    shape_mae_m=checkpoint["validation_shape_mae_m"],
                    checkpoint_sha256=sha256(folder / "best.pt"),
                    history_sha256=sha256(folder / "history.jsonl")))
            scores = [v["shape_mae_m"] for v in values]
            teachers[prior][mode] = dict(per_seed=values, mean=float(np.mean(scores)),
                                        sample_sd=float(np.std(scores, ddof=1)))
    write(root / "teacher_evidence.json", dict(teachers=teachers,
        metric="Scene18 validation crop shape MAE in metres; selected checkpoint including epoch0",
        frozen_inputs_and_training_sources_verified=True,
        reused_DA_checkpoint_hashes_verified=True))

    record = read(root / "paper_tables.json")
    for prior in ("weak", "da"):
        comparisons = {}
        for method in ("direct", "student0", "angle", "real"):
            gt = [read(root / f"evaluation/{prior}/scene20_gt/{method}_seed{seed}.json") for seed in SEEDS]
            pred = [read(root / f"evaluation/{prior}/scene20_pred/{method}_seed{seed}.json") for seed in SEEDS]
            groups = [str(int(row["frame"]) // 20) for row in gt[0]]
            comparisons[method] = paired(gt, pred, groups)
        record["comparisons"][prior]["mask_source_gt_to_pred"] = comparisons
    write(root / "paper_tables.json", record)
    chinese_report(root, record, teachers)
    with (root / "per_seed_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prior", "condition", "method", "seed", *METRICS])
        for prior, conditions in record["results"].items():
            for condition, methods in conditions.items():
                for method, item in methods.items():
                    if method != "base":
                        for index, seed in enumerate(SEEDS):
                            writer.writerow([prior, condition, method, seed,
                                *[item[metric]["per_seed"][index] for metric in METRICS]])
    with (root / "paper_tables.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prior", "condition", "method", "metric", "mean_m", "sample_sd_m"])
        for prior, conditions in record["results"].items():
            for condition, methods in conditions.items():
                for method, item in methods.items():
                    for metric in METRICS:
                        writer.writerow([prior, condition, method, metric,
                                         item[metric]["mean"], item[metric]["sample_sd"]])
    print("Verified sources, frozen inputs, reused DA weights and exported per-seed evidence")


def publish(root, destination):
    root, destination = root.resolve(), destination.resolve()
    assert root != destination and not destination.is_relative_to(root)
    shutil.copytree(root, destination, dirs_exist_ok=True)

    def checkpoint_locations(hashes):
        values = {}
        for source, expected in hashes.items():
            path = Path(source).resolve()
            if path.is_relative_to(root):
                path = destination / path.relative_to(root)
            values[path.relative_to(Path.cwd()).as_posix()] = expected
        return values

    for name in ("paper_tables.json", "core_report.json"):
        record = read(destination / name)
        record["workspace_record_sha256"] = sha256(root / name)
        record["sources"] = {
            (destination / Path(source).resolve().relative_to(root)).relative_to(Path.cwd()).as_posix(): expected
            for source, expected in record["sources"].items()
        }
        for source, expected in record["sources"].items():
            assert sha256(source) == expected
        write(destination / name, record)
    metadata = [destination / name for name in ("core_checkpoint_hashes.json", "all_checkpoint_hashes.json")]
    metadata += list(destination.glob("evaluation/weak/*/sources_seed*.json"))
    for path in metadata:
        write(path, checkpoint_locations(read(path)))
    for path in destination.glob("qualitative/*/inference.json"):
        value = read(path)
        value["checkpoints"] = checkpoint_locations(value["checkpoints"])
        write(path, value)
    path = destination / "qualitative/figures.json"
    if path.exists():
        value = read(path)
        for figure in value["figures"]:
            figure["source_checkpoint_hashes"] = checkpoint_locations(figure["source_checkpoint_hashes"])
        write(path, value)
    print("Published completed residual study:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/residual_v17"))
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    evidence(args.run_root)
    if args.publish:
        publish(args.run_root, args.publish)


if __name__ == "__main__":
    main()
