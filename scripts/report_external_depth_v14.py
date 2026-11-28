"""Stage-one external baseline results, before any strong-prior training test."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from depth_anything_v14 import ROOT, read, summarize, write


def main():
    names = ["current", "vits", "vitb"]
    result = {name: read(ROOT / "external" / f"{name}_summary.json") for name in names}
    seeds = [
        read(ROOT / "external" / f"ours_seed{s}_summary.json") for s in (42, 7, 123)
    ]
    keys = [
        "absolute_mae_m",
        "shape_mae_m",
        "mean_distance_error_m",
        "absrel",
        "rmse_m",
        "normalized_shape_mae",
        "depth_order_accuracy",
    ]
    result["ours_v12"] = {key: float(np.mean([r[key] for r in seeds])) for key in keys}
    result["ours_v12"]["seed_summaries"] = seeds
    rows = read("runs/kitti_confirmation_v13/vehicles.json")
    reference = [(r["frame"], r["object_id"], r["points"]) for r in rows]
    for name in names + [f"ours_seed{s}" for s in (42, 7, 123)]:
        records = read(ROOT / "external" / f"{name}_vehicles.json")
        assert [(r["frame"], r["object_id"], r["points"]) for r in records] == reference
        summary = summarize(records)
        for key in keys:
            assert (
                abs(
                    summary[key] - read(ROOT / "external" / f"{name}_summary.json")[key]
                )
                < 1e-10
            )
    write(ROOT / "external/final_analysis.json", result)
    order = ("current", "ours_v12", "vits", "vitb")
    with plt.rc_context({"font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7))
        for ax, key, title in zip(
            axes,
            ("absolute_mae_m", "shape_mae_m"),
            ("Vehicle absolute depth error", "Centered vehicle shape error"),
        ):
            values = [result[name][key] for name in order]
            bars = ax.bar(
                range(4), values, color=["#94a3b8", "#d77732", "#6ba7bb", "#3b788f"]
            )
            ax.set_xticks(
                range(4),
                ["DepthNet", "Existing pipeline", "DA-V2 Small", "DA-V2 Base"],
                rotation=20,
                ha="right",
                fontsize=8,
            )
            ax.set_title(title)
            ax.set_ylabel("MAE (m), lower is better")
            ax.set_ylim(0, max(values) * 1.2)
            ax.bar_label(
                bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=8
            )
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        fig.suptitle("Same 627 car observations at native laser pixels")
        fig.tight_layout()
        fig.savefig(ROOT / "external_comparison.png", dpi=220)
        plt.close(fig)
    labels = dict(
        current="原DepthNet整图主干",
        ours_v12="现有完整方案，三种子平均",
        vits="Depth Anything V2 Metric Small",
        vitb="Depth Anything V2 Metric Base",
    )
    text = "# 通用深度模型外部对比\n\n第一阶段完成：相同627个车辆实例、264张图像、279410个激光点；不做任何测试真值尺度或偏移拟合。\n\n| 模型 | 车辆绝对MAE/m | 车身形状MAE/m | 平均距离误差/m | AbsRel |\n|---|---:|---:|---:|---:|\n"
    for name in ("current", "ours_v12", "vits", "vitb"):
        r = result[name]
        text += f"| {labels[name]} | {r['absolute_mae_m']:.6f} | {r['shape_mae_m']:.6f} | {r['mean_distance_error_m']:.6f} | {r['absrel']:.6f} |\n"
    text += "\n![通用深度模型外部比较](external_comparison.png)\n\nDepth Anything Base的实际距离误差更低，现有方案的去均值车身形状误差更低。下一阶段用冻结Base生成D0，重新训练配对教师、学生和真实数据分支。\n\n本表在原图激光像素位置读取深度，现有方案使用部署时的插值残差回填；此前第十三轮的0.310575米为128像素图块形状直接采样评分，与本表原分辨率回填后的形状评分分开报告。\n\n官方室外米制模型在Virtual KITTI 2上训练，公开训练清单包含Scene18和Scene20。因此真实KITTI为主要外部比较，虚拟场景结果标为域内诊断。官方源码版本及权重哈希见[来源记录](official_sources.json)，全部逐车结果见external目录。\n"
    (ROOT / "阶段报告_中文.md").write_text(text, encoding="utf-8")
    print(
        {
            k: {m: r[m] for m in ("absolute_mae_m", "shape_mae_m")}
            for k, r in result.items()
        }
    )


if __name__ == "__main__":
    main()
