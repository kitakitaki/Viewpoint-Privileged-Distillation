"""Final strong-prior tables, report, bilingual methods and reproducibility."""

import json
from pathlib import Path
import re

import numpy as np

from depth_anything_v14 import ROOT, read, write
from train_strong_prior_v14 import model_path

KINDS = ("direct", "studentB", "studentD", "aux_none", "aux_vkitti", "aux_real")
LABELS = (
    "直接监督",
    "零角对照蒸馏",
    "角度教师蒸馏",
    "无辅助融合",
    "额外道路融合",
    "真实车辆融合",
)
ENGLISH = (
    "角度教师蒸馏",
    "Zero-angle control distill.",
    "Angle-teacher distill.",
    "No aux. fusion",
    "Extra road fusion",
    "Real-car fusion",
)


def table(data, chinese):
    labels = LABELS if chinese else ENGLISH
    caption = (
        "冻结Depth Anything Base上的匹配细化：三种子均值，单位米。上半部分$a=0$，下半部分使用同一共享距离模块。"
        if chinese
        else "Matched refinement of frozen DA-V2 Base: three-seed mean errors in metres. Upper rows fix $a=0$; lower rows use the same shared distance module."
    )
    header = (
        "方法 & 绝对MAE & 形状MAE & 距离误差"
        if chinese
        else "Method & Abs. MAE & Shape MAE & Mean error"
    )
    baseline = read(ROOT / "external/vitb_summary.json")
    rows = [
        header + r" \\",
        r"\hline",
        f"DA-V2 Base & {baseline['absolute_mae_m']:.6f} & {baseline['shape_mae_m']:.6f} & {baseline['mean_distance_error_m']:.6f} "
        + r"\\",
    ]
    flat = data["results"]["flat_car"]
    rows.append(
        f"{'平面车辆' if chinese else 'Flat car'} & {flat['absolute_mae_m']:.6f} & {flat['shape_mae_m']:.6f} & {flat['mean_distance_error_m']:.6f} "
        + r"\\"
    )
    for kind, label in zip(KINDS, labels):
        r = data["results"][f"{kind}_preserve_mean"]
        rows.append(
            f"{label} & {r['absolute_mae_m']:.6f} & {r['shape_mae_m']:.6f} & {r['mean_distance_error_m']:.6f} "
            + r"\\"
        )
    rows.append(r"\hline")
    for name, label in (
        ("mean_only_shared_distance", "仅共享距离" if chinese else "Mean offset only"),
        ("aux_real_shared_distance", "真实融合+距离" if chinese else "Real + offset"),
    ):
        r = data["results"][name]
        rows.append(f"{label} & {r['absolute_mae_m']:.6f} & {r['shape_mae_m']:.6f} & {r['mean_distance_error_m']:.6f} " + r"\\")
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            "\\caption{" + caption + "}",
            r"\label{tab:strongv14}",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrrr}",
            r"\hline",
            *rows,
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def wording(reduction, chinese=False):
    value = 100 * abs(reduction)
    return (
        ("下降" if reduction >= 0 else "增加") + f"{value:.2f}\\%"
        if chinese
        else ("decreases" if reduction >= 0 else "increases") + f" by {value:.2f}\\%"
    )


def comparison_plot(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = read(ROOT / "external/vitb_summary.json")
    rows = [base, data["results"]["flat_car"]] + [
        data["results"][f"{kind}_preserve_mean"] for kind in KINDS
    ] + [data["results"][name] for name in ("mean_only_shared_distance", "aux_real_shared_distance")]
    labels = ["DA-V2 Base", "Flat car", *ENGLISH, "Mean offset only", "Real + offset"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, key, title in zip(
        axes,
        ("absolute_mae_m", "shape_mae_m"),
        ("Vehicle absolute MAE (m)", "Centered vehicle shape MAE (m)"),
    ):
        values = [r[key] for r in rows]
        bars = ax.barh(labels, values, color=["#667785", "#b9b9b9"] + ["#66a1bf"] * 5 + ["#d28244", "#9ba89e", "#ad6334"])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.19)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    fig.suptitle("Fixed KITTI cohort: 627 cars; native laser pixels; three-seed means\nFrozen DA-V2 Base; upper refiners preserve mean, last two rows share a distance module")
    fig.savefig(ROOT / "strong_comparison.png", dpi=180)
    plt.close(fig)


def summary_text(data, chinese):
    r = data["results"]["aux_real_preserve_mean"]
    shared = data["results"]["aux_real_shared_distance"]
    d = data["comparisons"]["studentD_vs_direct_preserve_mean"]["shape_mae_m"]
    n = data["comparisons"]["real_vs_aux_none_preserve_mean"]["shape_mae_m"]
    v = data["comparisons"]["real_vs_aux_vkitti_preserve_mean"]["shape_mae_m"]
    if chinese:
        abstract = (
            "车辆观测角描述了实例的可见几何结构。本文将角度作为训练期特权信息，"
            "把教师的深度形状和空间特征亲和关系传递给不输入角度的学生。"
            "匹配学生共用视觉初始化、数据增强和优化设置。轻量深度主干实验中，"
            "角度教师的形状MAE从0.367米降至0.261米，学生相对直接监督改善约3\\%。"
            "3DRealCar通过无尺度形状监督和RGB-D联合重投影接入道路训练；"
            "新增400张KITTI图像中，627辆车的形状MAE相对无辅助和额外道路对照下降1.01\\%和0.97\\%。"
            "进一步使用冻结的Depth Anything V2米制Base重新训练24组匹配分支。"
            f"在同一真实道路原图激光点上，保持车辆平均深度的真实车辆融合绝对MAE为{r['absolute_mae_m']:.3f}米，"
            f"形状MAE为{r['shape_mae_m']:.3f}米；加入共享距离模块后绝对MAE为{shared['absolute_mae_m']:.3f}米。角度蒸馏相对直接监督的形状误差{wording(d['relative_reduction'], True)}，"
            f"真实辅助相对无辅助和额外道路分别{wording(n['relative_reduction'], True)}和{wording(v['relative_reduction'], True)}。"
            "本文分别报告绝对深度、车辆内部形状、平面车辆对照及三种子配对分析。"
            "部署网络仅接收RGB、先验深度和实例掩码，无需观测角预测。"
        )
        conclusion = (
            "轻量深度主干上，观测角特权提升了教师，几何与空间特征蒸馏将部分收益传递给无角度学生。"
            "真实RGB-D联合重投影在新增KITTI图像中超过了匹配道路对照。\n\n"
            f"强Depth Anything Base主干上，保持均值的真实融合绝对与形状MAE为{r['absolute_mae_m']:.3f}米和{r['shape_mae_m']:.3f}米，加入共享距离后绝对MAE为{shared['absolute_mae_m']:.3f}米；"
            f"角度蒸馏相对直接监督的形状误差{wording(d['relative_reduction'], True)}，"
            f"真实辅助相对无辅助及额外道路分别{wording(n['relative_reduction'], True)}和{wording(v['relative_reduction'], True)}。"
            "修正网络的收益与角度、真实数据的额外贡献由各自匹配对照区分。"
            "全部部署深度分支为五通道，不使用角度网络；车辆掩码外保留通用深度预测。\n"
        )
    else:
        abstract = (
            "Vehicle observation angle describes visible instance geometry. We use it as training-only privileged information, "
            "transferring teacher depth shape and spatial feature affinities to an angle-free student. "
            "Matched students share visual initialization, augmentation and optimization. With a lightweight depth prior, "
            "angle privilege reduces teacher shape MAE from 0.367 m to 0.261 m; student shape improves by approximately 3\\% over direct supervision. "
            "Scale-free shape supervision and joint RGB-D reprojection introduce 3DRealCar into road training. "
            "On 627 cars from 400 newly sampled KITTI images, shape MAE decreases by 1.01\\% and 0.97\\% against no-auxiliary and extra-road controls. "
            "We further retrain 24 matched branches on frozen Depth Anything V2 metric Base priors. "
            f"At the same native-image laser pixels, mean-preserving real-car fusion achieves {r['absolute_mae_m']:.3f} m absolute MAE "
            f"and {r['shape_mae_m']:.3f} m shape MAE; adding the shared distance module gives {shared['absolute_mae_m']:.3f} m absolute MAE. Angle distillation shape error {wording(d['relative_reduction'])} against direct supervision; "
            f"real supervision {wording(n['relative_reduction'])} and {wording(v['relative_reduction'])} against no-auxiliary and extra-road controls. "
            "We report absolute depth, within-car shape, a flat-car control and three-seed paired analysis separately. "
            "Deployment receives RGB, prior depth and instance masks without angle prediction."
        )
        conclusion = (
            "With a lightweight depth prior, observation-angle privilege improves the teacher, and geometry and spatial-feature distillation "
            "transfer part of that gain to an angle-free student. Joint real RGB-D reprojection exceeds matched road controls on newly sampled KITTI images.\n\n"
            f"On the strong Depth Anything Base prior, mean-preserving real-car fusion achieves {r['absolute_mae_m']:.3f} m absolute MAE and {r['shape_mae_m']:.3f} m shape MAE; adding shared distance gives {shared['absolute_mae_m']:.3f} m absolute MAE. "
            f"Angle-distilled shape error {wording(d['relative_reduction'])} against direct supervision; real supervision {wording(n['relative_reduction'])} "
            f"and {wording(v['relative_reduction'])} against no-auxiliary and extra-road controls. "
            "Matched controls separate refiner gains from the incremental contributions of angle and real data. "
            "Every deployed depth branch has five channels without an angle network; pixels outside vehicle masks retain the general depth prediction.\n"
        )
    return abstract, conclusion


def manuscript(data):
    math1 = "\\begin{equation}\ns_k=C_M(D_{\\rm DA})+C_M(r_k).\n\\end{equation}\n"
    math2 = "\\begin{equation}\nD_{\\rm final}=D_{\\rm DA}+C_M(\\mathcal U[0.75r_D+0.25r_R])+a.\n\\end{equation}\n"
    for chinese, path in (
        (False, Path("manuscript/paper.tex")),
        (True, Path("manuscript/chinese/paper_zh.tex")),
    ):
        text = path.read_text(encoding="utf-8")
        if chinese:
            method = (
                "\\subsection{强米制主干上的残差细化}\n在冻结的Depth Anything V2室外米制Base上重新训练细化模型。官方518输入流程生成原分辨率D0，不进行测试真值尺度拟合。教师和学生采用共同的小型残差结构：\n"
                + math1
                + "输出层从零开始，因此初始深度保持主干预测。零角对照教师$T_0$使用零角度通道，角度教师$T_{\alpha}$使用真值角度；学生从共同的零角对照教师视觉参数初始化，比较直接监督、零角对照蒸馏和角度教师蒸馏。三个种子均训练15轮，Scene18按形状误差选择检查点，并包括第0轮。相对形状与角度辅助任务、损失权重和0.25融合比例沿用前述方案。仅在车辆掩码内更新：\n"
                + math2
                + "其中，$r$为图块残差，$\\mathcal U$表示插值回原图，$M$为冻结预测掩码。主比较设$a=0$，在输出裁剪至0.1--80米前保持车辆平均深度；另训练一个零初始化的共享距离模块，仅按Scene18距离误差选定，并独立报告该版本。所有模型均在真实KITTI评分前固定。\n"
            )
            marker = r"\section{实验设置}"
            result = "\\subsection{强主干匹配训练结果}\n表\\ref{tab:strongv14}报告两种固定距离设置的原图激光点比较。平面车辆将先验在预测掩码内的均值铺满车身，作为无形状学习的对照。每个种子的结果和全部图像聚类区间保存在完整报告中。\n"
        else:
            method = (
                "\\subsection{Residual Refinement of a Strong Metric Prior}\nWe retrain refiners on frozen Depth Anything V2 outdoor metric Base priors, using official 518-input inference at native output resolution without test-GT scale fitting. Teachers and students share a small residual architecture:\n"
                + math1
                + "The output layer starts at zero, preserving the prior prediction. The zero-angle control teacher $T_0$ receives zero angle channels; the angle-conditioned teacher $T_{\\alpha}$ receives true angles. Students share the visual initialization of $T_0$, comparing direct supervision and zero-angle-control and angle-teacher distillation. Three seeds train for 15 epochs; Scene18 shape error selects checkpoints including epoch zero. Relative-shape and view tasks, loss weights and the 0.25 fusion coefficient follow the preceding recipe. Updates within each vehicle mask are:\n"
                + math2
                + "Here $r$ is a crop residual, $\\mathcal U$ interpolates to the native image and $M$ is the frozen predicted mask. The main comparison fixes $a=0$ to preserve vehicle mean depth before output clipping to 0.1--80 m. A separate zero-initialized shared distance module is selected only by Scene18 distance error and reported independently. All models are fixed before real-KITTI scoring.\n"
            )
            marker = r"\section{Experimental Setup}"
            result = "\\subsection{Matched Training on the Strong Prior}\nTable~\\ref{tab:strongv14} reports native laser-pixel errors under both fixed distance settings. Flat car fills each predicted mask with its prior mean, providing a no-shape-learning control. Seed-level records and all image-cluster intervals are retained in the full report.\n"
        begin, end = "% BEGIN V14 METHOD\n", "% END V14 METHOD\n"
        block = begin + method + end + "\n"
        if begin in text:
            a, b = text.index(begin), text.index(end) + len(end)
            text = text[:a] + block + text[b:]
        else:
            assert marker in text
            text = text.replace(marker, block + marker)
        for control in ("DA", "aux_none", "aux_vkitti"):
            key = (
                "aux_real_preserve_mean_vs_DA"
                if control == "DA"
                else f"real_vs_{control}_preserve_mean"
            )
            c = data["comparisons"][key]
            a, s = c["absolute_mae_m"], c["shape_mae_m"]
            lo, hi = s["image_cluster_interval_95_m"]
            label = {
                "DA": ("DA-V2 Base", "DA-V2 Base"),
                "aux_none": ("无辅助融合", "no-auxiliary fusion"),
                "aux_vkitti": ("额外道路融合", "extra-road fusion"),
            }[control]
            if chinese:
                result += f"真实融合相对{label[0]}，绝对MAE{wording(a['relative_reduction'],True)}，形状MAE{wording(s['relative_reduction'],True)}；形状在{s['improved_seeds']}/3种子改善，差值的95\\%图像聚类区间为$[{lo:.6f},{hi:.6f}]$米。\n"
            else:
                result += f"Against {label[1]}, real-car fusion absolute MAE {wording(a['relative_reduction'])} and shape MAE {wording(s['relative_reduction'])}; shape improves in {s['improved_seeds']}/3 seeds, with a 95\\% image-cluster difference interval of $[{lo:.6f},{hi:.6f}]$ m.\n"
        d = data["comparisons"]["studentD_vs_direct_preserve_mean"]["shape_mae_m"]
        b = data["comparisons"]["studentD_vs_studentB_preserve_mean"]["shape_mae_m"]
        flat = data["comparisons"]["real_vs_flat_car"]["shape_mae_m"]
        if chinese:
            result += f"角度蒸馏相对直接监督和零角对照蒸馏的形状误差分别{wording(d['relative_reduction'], True)}和{wording(b['relative_reduction'], True)}；真实融合相对平面车辆{wording(flat['relative_reduction'], True)}。\n"
        else:
            result += f"Angle-distilled shape error {wording(d['relative_reduction'])} against direct supervision and {wording(b['relative_reduction'])} against zero-angle-control distillation; real-car fusion {wording(flat['relative_reduction'])} against flat car.\n"
        shared = data["comparisons"]["aux_real_shared_distance_vs_DA"]["absolute_mae_m"]
        offset = data["comparisons"]["aux_real_vs_mean_only"]["absolute_mae_m"]
        if chinese:
            result += f"共享距离版本相对原Base及仅距离修正的绝对MAE分别{wording(shared['relative_reduction'], True)}和{wording(offset['relative_reduction'], True)}。\n"
        else:
            result += f"The shared-distance variant absolute MAE {wording(shared['relative_reduction'])} against unchanged Base and {wording(offset['relative_reduction'])} against mean-offset-only correction.\n"
        dense = read(ROOT / "dense_diagnostic/final_analysis.json")
        dr, db = dense["results"]["aux_real_preserve_mean"], dense["results"]["DA_Base"]
        if chinese:
            result += f"Scene20稠密真值掩码诊断覆盖{dense['vehicles']}辆车，Base与真实融合的绝对MAE为{db['absolute_mae_m']:.6f}和{dr['absolute_mae_m']:.6f}米，形状MAE为{db['shape_mae_m']:.6f}和{dr['shape_mae_m']:.6f}米；该场景包含在官方主干训练清单中。\n"
        else:
            result += f"The dense GT-mask Scene20 diagnostic covers {dense['vehicles']} cars: Base and real-car fusion absolute MAE are {db['absolute_mae_m']:.6f} and {dr['absolute_mae_m']:.6f} m, with shape MAE {db['shape_mae_m']:.6f} and {dr['shape_mae_m']:.6f} m. This scene appears in the official prior training list.\n"
        result += table(data, chinese)
        begin, end = "% BEGIN V14 STRONG RESULTS\n", "% END V14 STRONG RESULTS\n"
        block = begin + result + end + "\n"
        if begin in text:
            a, b = text.index(begin), text.index(end) + len(end)
            text = text[:a] + block + text[b:]
        else:
            marker = (
                "\\begin{samepage}\n\\section{"
                + ("结论" if chinese else "Conclusion")
                + "}"
            )
            assert marker in text
            text = text.replace(marker, block + marker)
        abstract, conclusion = summary_text(data, chinese)
        text = re.sub(r"(\\begin\{abstract\}\n).*?(\n\\end\{abstract\})", lambda m: m[1] + abstract + m[2], text, flags=re.S)
        title = "结论" if chinese else "Conclusion"
        pattern = r"(\\section\{" + title + r"\}\n).*?(\\end\{samepage\})"
        text, count = re.subn(pattern, lambda m: m[1] + conclusion + m[2], text, flags=re.S)
        assert count == 1
        path.write_text(text, encoding="utf-8")


def main():
    data = read(ROOT / "strong_evaluation/final_analysis.json")
    lines = [
        "# 强通用深度主干上的完整实验报告",
        "",
        "固定Depth Anything V2 Metric Outdoor Base，完成24组教师／学生／辅助分支训练，每组15轮，随机种子42、7、123。所有参数和检查点仅按Scene18选择。真实KITTI沿用627车、264图、279410激光点，按车辆实例等权，不进行测试真值尺度拟合。",
        "",
        "## 保持车辆平均深度的主比较",
        "",
        "| 方法 | 绝对MAE/m | 形状MAE/m | 平均距离误差/m |",
        "|---|---:|---:|---:|",
    ]
    baseline = read(ROOT / "external/vitb_summary.json")
    lines.append(
        f"| DA-V2 Base | {baseline['absolute_mae_m']:.6f} | {baseline['shape_mae_m']:.6f} | {baseline['mean_distance_error_m']:.6f} |"
    )
    flat = data["results"]["flat_car"]
    lines.append(
        f"| 掩码内平面车辆 | {flat['absolute_mae_m']:.6f} | {flat['shape_mae_m']:.6f} | {flat['mean_distance_error_m']:.6f} |"
    )
    for mode in ("preserve_mean", "shared_distance"):
        if mode == "shared_distance":
            lines += [
                "",
                "## 加入共享距离模块",
                "",
                "| 方法 | 绝对MAE/m | 形状MAE/m | 平均距离误差/m |",
                "|---|---:|---:|---:|",
            ]
            r = data["results"]["mean_only_shared_distance"]
            lines.append(
                f"| 仅共享距离修正 | {r['absolute_mae_m']:.6f} | {r['shape_mae_m']:.6f} | {r['mean_distance_error_m']:.6f} |"
            )
        for kind, label in zip(KINDS, LABELS):
            r = data["results"][f"{kind}_{mode}"]
            lines.append(
                f"| {label} | {r['absolute_mae_m']:.6f} | {r['shape_mae_m']:.6f} | {r['mean_distance_error_m']:.6f} |"
            )
    lines += [
        "",
        "## 形状幅度与像素深度次序",
        "",
        "归一化形状MAE分别对预测和实测起伏除以各自RMS，检查去掉整体起伏幅度后的空间形状。次序准确率复用固定参考点对；完全相同的预测深度按0.5计分，因此平面车辆为0.5。以下为保持车辆平均深度的设置。",
        "",
        "| 方法 | 归一化形状MAE | 深度次序准确率 |",
        "|---|---:|---:|",
    ]
    for label, r in [("DA-V2 Base", baseline), ("平面车辆", flat)] + [
        (label, data["results"][f"{kind}_preserve_mean"])
        for kind, label in zip(KINDS, LABELS)
    ]:
        lines.append(f"| {label} | {r['normalized_shape_mae']:.6f} | {r['depth_order_accuracy']:.6f} |")
    lines += ["", "![强主干对比](strong_comparison.png)", "", "## 配对比较与重复训练", ""]
    for name, values in data["comparisons"].items():
        if values:
            lines += [
                f"### {name}",
                "",
                "| 指标 | 误差差值/m | 相对下降 | 改善种子 | 图像聚类95%区间/m |",
                "|---|---:|---:|---:|---|",
            ]
            for key, c in values.items():
                lo, hi = c["image_cluster_interval_95_m"]
                lines.append(
                    f"| {key} | {c['difference_m']:+.6f} | {100*c['relative_reduction']:.3f}% | {c['improved_seeds']}/3 | [{lo:.6f}, {hi:.6f}] |"
                )
            lines.append("")
    dense = read(ROOT / "dense_diagnostic/final_analysis.json")
    lines += [
        "## 稠密虚拟道路诊断",
        "",
        f"Scene20 clone，{dense['vehicles']}个车辆观测、{dense['frames']}帧、{dense['valid_pixels']}个有效原图像素，使用真值实例掩码。Scene20在官方DA米制主干的训练清单内，故此项用于域内诊断。",
        "",
        "| 方法 | 绝对MAE/m | 形状MAE/m | 平均距离误差/m |",
        "|---|---:|---:|---:|",
    ]
    for key, label in [("DA_Base", "DA-V2 Base"), ("flat_car", "平面车辆")] + [
        (f"{kind}_{mode}", f"{label}（{'保持均值' if mode == 'preserve_mean' else '共享距离'}）")
        for mode in ("preserve_mean", "shared_distance")
        for kind, label in zip(KINDS, LABELS)
    ]:
        r = dense["results"][key]
        lines.append(f"| {label} | {r['absolute_mae_m']:.6f} | {r['shape_mae_m']:.6f} | {r['mean_distance_error_m']:.6f} |")
    lines.append("")
    logs = []
    for seed in (42, 7, 123):
        for kind in ("teacherB", "teacherD", *KINDS):
            folder = model_path(kind, seed)
            complete = read(folder / "complete.json")
            history = [
                json.loads(line)
                for line in (folder / "history.jsonl").read_text().splitlines()
            ]
            assert len(history) == 15 and history[-1]["epoch"] == 15
            logs.append(
                dict(
                    kind=kind,
                    seed=seed,
                    **{
                        k: complete[k]
                        for k in ("epochs", "best_validation_shape_mae_m")
                    },
                )
            )
    write(
        ROOT / "training_audit.json",
        dict(complete_branches=24, epochs_each=15, runs=logs),
    )
    lines += [
        "## Scene18检查点验证结果",
        "",
        "以下为各原始分支的128像素图块形状MAE，未做0.75／0.25融合；用于说明检查点选择及教师是否得到角度收益。真实道路主表则使用原分辨率残差回填并单独评价，二者分别报告。",
        "",
        "| 分支 | 种子42/m | 种子7/m | 种子123/m | 三种子均值/m |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, label in [("teacherB", "零角对照教师 T_0"), ("teacherD", "角度教师 T_\\alpha"), *zip(KINDS, LABELS)]:
        values = [r["best_validation_shape_mae_m"] for r in logs if r["kind"] == kind]
        lines.append(f"| {label} | " + " | ".join(f"{v:.6f}" for v in [*values, np.mean(values)]) + " |")
    lines.append("")
    lines += [
        "## 实现与数据核对",
        "",
        "采用零初始化的加法残差，在训练开始时完整保留DA深度。直接监督、零角对照教师与角度教师蒸馏保持相同视觉初始化和主要训练顺序；三个辅助分支保持同一主要批次、翻转安排和更新数。相对形状头与角度头只参与训练。",
        "",
        "平面车辆把先验在完整预测掩码内的平均深度铺满整辆车，无需训练，用于检查改进是否超过简单压平。距离误差在实测点上计算；均值保持约束作用于完整预测掩码，两者的像素集合不同。输出物理范围裁剪造成的掩码均值漂移和裁剪像素数保存在逐车记录中。",
        "",
        "车辆平均深度保持与共享距离修正两种设置均按既定协议报告；不根据KITTI选择其中一个。原图残差在完整冻结预测掩码内重新去均值，参考点恢复到原图激光坐标。",
        "",
        "官方DA室外米制训练清单包括Scene18和Scene20，虚拟场景属于域内诊断。本轮模型复用已有真实KITTI诊断样本，未称为新独立样本确认。",
        "",
        "18个学生／辅助分支已导出为五通道模型并核验CPU输出一致性，独立RGB推理保存D0、最终深度及逐车中间产物。",
        "",
        "## 证据与复现",
        "",
        "[外部基线比较](阶段报告_中文.md)、[完整强主干结果](strong_evaluation/final_analysis.json)、[协议](protocol.json)、[官方来源](official_sources.json)、[训练审计](training_audit.json)、[推理中间产物](rgb_only_demo/whole_frame.png)。",
        "",
    ]
    (ROOT / "完整报告_中文.md").write_text("\n".join(lines), encoding="utf-8")
    commands = """# 复现说明

Python环境：D:/Ananconda/envs/sdc-depth/python.exe。工作目录为项目根目录。实际包版本见[环境记录](environment.json)；本轮新增opencv-python-headless==4.10.0.84，官方网络使用PyTorch注意力回退，无需xFormers。

1. `python scripts/setup_depth_anything_v14.py` 获取官方代码及Small/Base米制权重。
2. `python scripts/evaluate_external_depth_v14.py vits`、`vitb`、`current` 分别生成外部基线。
3. `python scripts/prepare_depth_anything_v14.py` 缓存道路图块与冻结Base深度。
4. `python scripts/prepare_reprojected_real_v12.py --depth-model dav2-base --run-root runs/depth_anything_v14/real_preparation --data-root data/depth_anything_v14/real` 生成匹配真实辅助缓存。
5. `python scripts/train_strong_prior_v14.py` 训练所有匹配分支。已完成的分支以complete.json标记并跳过。
6. `python scripts/evaluate_strong_prior_v14.py` 评价两种距离设置、导出18个五通道分支。
7. `python scripts/predict_strong_prior_v14.py --image <RGB路径>` 运行无角度、无真值的完整推理。

默认部署固定为D学生与真实辅助分支的0.75/0.25融合，保留DA的车辆平均深度；`--mean-mode shared_distance` 使用独立按Scene18选择的距离模块。

外部模型与训练权重、源码版本均有哈希记录，不使用测试真值拟合尺度。原分辨率回填与历史128像素图块采样指标分别报告。
"""
    (ROOT / "README_reproduce_中文.md").write_text(commands, encoding="utf-8")
    comparison_plot(data)
    manuscript(data)
    r = data["results"]["aux_real_preserve_mean"]
    overview = [
        "# 论文中文概述",
        "",
        "## 本轮补充：与通用深度模型的车辆区域比较",
        "",
        "已完成Depth Anything V2室外米制Small/Base的外部比较，以及冻结Base上的24组匹配训练：3个随机种子，每个种子8组，各15轮；另有所有分支共用的距离修正模块。真实KITTI使用同一627个车辆观测、264张图像和279410个激光点，按车辆实例等权，不用测试真值拟合尺度。",
        "",
        "| 方法 | 车辆绝对MAE/m | 车辆形状MAE/m |",
        "|---|---:|---:|",
        f"| Depth Anything V2 Metric Small | {read(ROOT / 'external/vits_summary.json')['absolute_mae_m']:.6f} | {read(ROOT / 'external/vits_summary.json')['shape_mae_m']:.6f} |",
        f"| Depth Anything V2 Metric Base | {baseline['absolute_mae_m']:.6f} | {baseline['shape_mae_m']:.6f} |",
        f"| Base＋平面车辆对照 | {flat['absolute_mae_m']:.6f} | {flat['shape_mae_m']:.6f} |",
    ]
    for kind, label in zip(KINDS, LABELS):
        value = data["results"][f"{kind}_preserve_mean"]
        overview.append(f"| Base＋{label} | {value['absolute_mae_m']:.6f} | {value['shape_mae_m']:.6f} |")
    for name, label in (("mean_only_shared_distance", "仅共享距离"), ("aux_real_shared_distance", "真实融合＋共享距离")):
        value = data["results"][name]
        overview.append(f"| Base＋{label} | {value['absolute_mae_m']:.6f} | {value['shape_mae_m']:.6f} |")
    overview += [
        "",
        "表中前六个训练细化分支保持完整预测车辆掩码内的平均深度；最后两行使用同一个距离模块改变整车距离。两种设置在评分前已固定并分别报告。",
        "",
        "绝对MAE直接比较预测深度与激光深度；形状MAE先分别减去这辆车在参考点上的预测和实测平均深度，再比较每个像素的深度起伏。两者都以米计。完整报告还给出归一化形状误差、深度次序准确率和图像聚类配对区间。",
        "",
        "## 两种额外信息到底贡献多少",
        "",
    ]
    for key, label in (
        ("studentD_vs_direct_preserve_mean", "角度教师蒸馏相对直接监督"),
        ("studentD_vs_studentB_preserve_mean", "角度教师蒸馏相对无角度教师蒸馏"),
        ("real_vs_aux_none_preserve_mean", "真实车辆辅助相对无辅助融合"),
        ("real_vs_aux_vkitti_preserve_mean", "真实车辆辅助相对额外道路融合"),
        ("real_vs_flat_car", "真实融合相对平面车辆对照"),
    ):
        c = data["comparisons"][key]["shape_mae_m"]
        verb = "下降" if c["relative_reduction"] >= 0 else "增加"
        lo, hi = c["image_cluster_interval_95_m"]
        overview.append(f"- {label}：形状MAE{verb}{100*abs(c['relative_reduction']):.3f}%，{c['improved_seeds']}/3种子改善，误差差值的95%区间为[{lo:.6f}, {hi:.6f}]米。")
    overview += [
        "",
        "## 模型怎么运行",
        "",
        "整图RGB分别进入冻结Depth Anything Base和冻结COCO Mask R-CNN，得到米制先验深度，以及车辆类别、框和实例掩码。每辆车的RGB、深度与掩码组成五通道图块，输入两个已导出的修正分支。D学生与真实辅助分支按0.75／0.25固定融合，得到深度残差；回填原图时在车辆掩码内重新去均值。车辆掩码外保留基础深度。推理不预测角度、不输入真值、相机内参或车辆尺寸。",
        "",
        "训练时，零角对照教师 T_0 使用零角度通道，角度教师 T_\\alpha 使用真值观测角；比较直接监督、零角对照蒸馏与角度教师蒸馏。辅助训练分别使用无额外数据、额外道路数据及真实车辆数据，并匹配主要批次与更新数。3DRealCar提供18辆训练车466个视图，用实测光轴深度、相机位姿和车长构造无尺度形状及角标签；RGB与几何共同重投影到道路相机视角后重新计算D0。道路米制监督确定最终输出单位。角度头与相对形状头只在训练中使用。",
        "",
        "所有新分支只按Scene18选择检查点和共享距离模块。官方DA米制主干的训练清单本身包括Scene18/Scene20，所以虚拟Scene20作为域内稠密诊断，真实KITTI作为本轮主要外部比较。本轮复用了已有KITTI样本。",
        "",
        "## 之前已经完成的实验",
        "",
        "轻量ResNet-18深度主干上的原角度蒸馏实验，把道路形状误差从0.3205降至0.3107米。旧v8真实监督在两辆未见扫描车辆60视图上，把归一化形状MAE从0.6638降到0.5924；该扫描域结果与道路模型分开报告。",
        "",
        "第十二轮3DRealCar联合重投影在原80帧诊断中得到0.343655米；第十三轮冻结模型后新增400帧，形状MAE为0.310575米，优于无辅助0.313737米和额外道路0.313608米，三个种子均改善。上述是128像素图块形状直接采样评分；第十四轮改为部署残差回填后的原图激光点评分，旧完整方案形状MAE为0.330036米，两种评分分别报告。历史全部正负结果见阶段报告。",
        "",
        "阅读：[中文全文](paper_zh.md)、[中文PDF](论文中文版.pdf)、[英文稿](paper.tex)。",
        "",
        "本轮：[完整报告](../runs/depth_anything_v14/完整报告_中文.md)、[结果图](../runs/depth_anything_v14/strong_comparison.png)、[推理各分支输出](../runs/depth_anything_v14/rgb_only_demo/vehicle_stages.png)、[复现说明](../runs/depth_anything_v14/README_reproduce_中文.md)。",
        "",
    ]
    Path("manuscript/中文概述.md").write_text("\n".join(overview), encoding="utf-8")
    print("STRONG_REPORT_AND_BILINGUAL_SOURCES_UPDATED", flush=True)


if __name__ == "__main__":
    main()
