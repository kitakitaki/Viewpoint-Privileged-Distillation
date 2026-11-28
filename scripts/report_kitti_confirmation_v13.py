"""Audit and report the new, frozen-model KITTI confirmation cohort."""

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_kitti_real_transfer import compare

ROOT = Path("runs/kitti_confirmation_v13")
OLD = Path("runs/reprojected_real_v12/kitti_diagnostic")
SOURCES = ("base", "none", "vkitti", "real")
SEEDS = (42, 7, 123)
NAMES = dict(
    base="原角度蒸馏学生",
    none="无辅助融合",
    vkitti="额外道路融合",
    real="3DRealCar重投影融合",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive_paper():
    destination = ROOT / "paper_before_v13"
    if (destination / "manifest.json").exists():
        return
    paths = [
        "paper.tex",
        "paper_zh.md",
        "中文概述.md",
        "论文中文版.pdf",
        "论文中文版.build.json",
        "chinese/paper_zh.tex",
        "chinese/translation_check.json",
        "build/paper.pdf",
        "build/paper.build.json",
    ]
    manifest = {}
    for name in paths:
        source, target = Path("manuscript") / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest[name] = sha(source)
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def audit():
    p = read(ROOT / "protocol.json")
    old_ids = set(read("runs/kitti_real_evaluation/protocol.json")["frame_ids"])
    ids = set(p["frame_ids"])
    assert len(ids) == 400 and not ids & old_ids
    rng = np.random.default_rng(20261126)
    selected = []
    for group in np.array_split(np.arange(7481), 20):
        available = [i for i in group if f"{i:06d}" not in old_ids]
        selected.extend(rng.choice(available, 20, replace=False).tolist())
    assert ids == {f"{i:06d}" for i in selected}
    for record in p["models"].values():
        assert sha(record["checkpoint"]) == record["sha256"]
    rows = read(ROOT / "vehicles.json")
    cohort = read(ROOT / "cache_summary.json")
    result = read(ROOT / "final_analysis.json")
    assert cohort["cars"] == len(rows)
    assert cohort["laser_points"] == sum(r["points"] for r in rows)
    assert all(r["frame"] in ids for r in rows)
    expected = [(r["frame"], r["object_id"], r["points"]) for r in rows]
    records = {}
    for source in SOURCES:
        records[source] = []
        values = []
        for seed in SEEDS:
            scores = read(ROOT / f"{source}_seed{seed}_scores.json")
            cars = read(ROOT / f"{source}_seed{seed}_vehicles.json")
            assert [(r["frame"], r["object_id"], r["points"]) for r in cars] == expected
            assert not scores["inference_angles"] and not scores["gt_input_to_refiner"]
            value = float(np.mean([r["shape_mae_m"] for r in cars]))
            assert abs(value - scores["shape_mae_m"]) < 1e-12
            values.append(value)
            records[source].append(cars)
        assert (
            abs(np.mean(values) - result["results"][source]["mean_shape_mae_m"]) < 1e-12
        )
    for source in SOURCES[:-1]:
        recomputed = compare(records[source], records["real"])
        for key, value in recomputed.items():
            assert np.allclose(
                value, result["comparisons"][source][key], atol=1e-12, rtol=0
            )
    for row in rows:
        with np.load(row["file"]) as sample:
            assert sample["x"].shape == (5, 128, 128)
            assert len(sample["point_depth_m"]) == row["points"]
            assert np.isfinite(sample["x"]).all()
            assert set(np.unique(sample["x"][4])).issubset({0, 1})
    evidence = dict(
        selected_frames=400,
        original_frame_overlap=0,
        sampling_reproduced=True,
        frozen_checkpoint_hashes_verified=len(p["models"]),
        matched_score_records=12,
        cars=len(rows),
        images=cohort["frames_with_evaluated_cars"],
        laser_points=cohort["laser_points"],
        cache_input_channels=5,
        angle_or_GT_inputs=False,
        paired_bootstrap_recomputed=True,
        final_analysis_sha256=sha(ROOT / "final_analysis.json"),
        result_rule_passed=read(ROOT / "confirmation_decision.json")["passed"],
        verified=True,
    )
    (ROOT / "verification.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    return cohort, result


def figure(result):
    old = read(OLD / "final_analysis.json")
    labels = ["Original", "No auxiliary", "Extra road", "Real cars"]
    colors = ["#94a3b8", "#64748b", "#4c8aa3", "#d77732"]
    with plt.rc_context({"font.size": 10}):
        fig, axes = plt.subplots(
            1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.25]}
        )
        for ax, title, data in zip(
            axes[:2],
            ["Original 80 sampled frames", "New 400 sampled frames"],
            [old, result],
        ):
            values = [data["results"][s]["mean_shape_mae_m"] for s in SOURCES]
            errors = [data["results"][s]["std_shape_mae_m"] for s in SOURCES]
            ax.bar(np.arange(4), values, yerr=errors, capsize=3, color=colors)
            ax.set_xticks(np.arange(4), labels, rotation=28, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel("Centered shape MAE (m)")
            ax.set_ylim(0, max(values) * 1.16)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        ax = axes[2]
        for i, (data, color, label, shift) in enumerate(
            [
                (old, "#8294a7", "Original cohort", -0.12),
                (result, "#d77732", "New cohort", 0.12),
            ]
        ):
            for j, control in enumerate(("none", "vkitti")):
                c = data["comparisons"][control]
                mean = 1000 * c["real_minus_control_shape_mae_m"]
                low, high = 1000 * np.asarray(c["image_cluster_interval_95_m"])
                ax.errorbar(
                    mean,
                    j + shift,
                    xerr=[[mean - low], [high - mean]],
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=label if j == 0 else None,
                )
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_yticks([0, 1], ["vs. no auxiliary", "vs. extra road"])
        ax.invert_yaxis()
        ax.set_title("Real minus matched control", fontsize=10)
        ax.set_xlabel("Shape MAE difference (mm); 95% image CI")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(ROOT / "confirmation_comparison.png", dpi=240)
        plt.close(fig)


def report(cohort, result):
    decision = read(ROOT / "confirmation_decision.json")
    conclusion = (
        "通过预先固定的确认规则" if decision["passed"] else "未通过预先固定的确认规则"
    )
    lines = [
        "# 第十三轮：新增400帧真实道路的冻结模型确认",
        "",
        f"结论：{conclusion}。本轮复用第十二轮模型，没有训练、检查点选择、权重调整或阈值修改。",
        "",
        f"新增400张KITTI图像中，{cohort['frames_with_evaluated_cars']}张图像有可评价车辆，共{cohort['cars']}个车辆实例、{cohort['laser_points']}个实测激光点。与原80张图像没有重叠；两个样本组分别报告。",
        "",
        "## 主结果",
        "",
        "| 模型 | 形状MAE均值±样本标准差/m | 归一化形状MAE | 深度排序准确率 |",
        "|---|---:|---:|---:|",
    ]
    for source in SOURCES:
        r = result["results"][source]
        lines.append(
            f"| {NAMES[source]} | {r['mean_shape_mae_m']:.6f} ± {r['std_shape_mae_m']:.6f} | {r['normalized_shape_mae']:.6f} | {r['depth_order_accuracy']:.6f} |"
        )
    lines += [
        "",
        "主指标：每辆车仅在同一组实测点上分别去均值，再计算预测与参考的平均绝对误差；车辆实例等权，最后平均三个训练种子。数值衡量可见车身的内部深度起伏。",
        "",
        "## 匹配对照与不确定性",
        "",
    ]
    for source in SOURCES[:-1]:
        c = result["comparisons"][source]
        low, high = c["image_cluster_interval_95_m"]
        lines += [
            f"相对{NAMES[source]}：形状MAE变化为{c['real_minus_control_shape_mae_m']:+.6f}米，相对改善{100*c['relative_shape_reduction']:.3f}%；{c['real_improved_seeds']}/3种子改善，{c['improved_images']}/{c['frames']}张图像改善。按图像聚类的5000次配对重采样95%区间为[{low:.6f}, {high:.6f}]米。",
            "",
        ]
    lines += [
        "## 每个训练种子",
        "",
        "| 种子 | 原学生 | 无辅助 | 额外道路 | 真实重投影 |",
        "|---|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        lines.append(
            f"| {seed} | "
            + " | ".join(
                f"{result['results'][s]['seeds'][str(seed)]['shape_mae_m']:.6f}"
                for s in SOURCES
            )
            + " |"
        )
    lines += [
        "",
        "![原诊断组与新增确认组](confirmation_comparison.png)",
        "",
        "## 流程与判定",
        "",
        "1. 在7481张公开标注训练图像的索引上均分20段，每段固定随机抽取20张，随机种子20261126；剔除原80张图像。读取新图像和标签前，保存12个源检查点的SHA256、采样ID、评价规则与确认条件。",
        "2. 从官方公开镜像按ZIP文件成员下载RGB、激光扫描、标定和标签，逐文件核验CRC。整图深度由冻结DepthNet预测；车辆位置、类别和掩码由冻结Mask R-CNN给出。",
        "3. 按原规则匹配车辆：Car、截断≤0.5、遮挡≤2、框高≥40像素；检测分数≥0.5、掩码≥1000像素、框IoU≥0.5。投影激光点做最近深度去重，仅保留掩码与标注三维车框内、离地至少0.1米的点；每车至少30点。",
        "4. 四组模型、三个种子输入相同RGB/D0/掩码，输出车辆形状；融合系数固定0.25。角度、相机标定、三维框和激光深度不送入细化网络。标签只用于选择参考点和评分。",
        "5. 预先固定的确认条件：真实组平均误差同时低于无辅助和额外道路；对每个对照至少2/3种子改善；两项按图像聚类的95%配对区间上界均小于0。",
        "",
        "## 复现与产物",
        "",
        "```powershell",
        "D:\\Ananconda\\envs\\sdc-depth\\python.exe scripts/kitti_confirmation_v13.py score",
        "D:\\Ananconda\\envs\\sdc-depth\\python.exe scripts/report_kitti_confirmation_v13.py",
        "```",
        "",
        "原始图像和扫描位于`data/kitti_confirmation_v13/training/`；缓存位于`data/kitti_confirmation_v13/rois/`。",
        "[采样及模型冻结协议](protocol.json)、[逐车清单](vehicles.json)、[完整结果](final_analysis.json)、[确认判定](confirmation_decision.json)、[复核记录](verification.json)。旧版双语论文在[更新前存档](paper_before_v13/manifest.json)，不覆盖原80帧结果。",
        "",
        "本轮没有新增训练模型。虚拟道路、原图预测掩码、整图AbsRel与扫描域结果沿用第十二轮，各自的正负结果保持原样。自动关机已在用户继续任务时取消。",
        "",
    ]
    (ROOT / "实验报告_中文.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    cohort, result = audit()
    archive_paper()
    figure(result)
    report(cohort, result)
    print(json.dumps(read(ROOT / "verification.json")))


if __name__ == "__main__":
    main()
