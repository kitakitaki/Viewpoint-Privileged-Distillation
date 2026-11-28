"""Synchronize the new fixed-model confirmation result in both paper sources."""

import json
from pathlib import Path

from report_kitti_confirmation_v13 import archive_paper

ROOT = Path("runs/kitti_confirmation_v13")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(old, new, chinese):
    caption = (
        "KITTI实测车身形状，三种子均值；MAE附样本标准差。原80帧抽样得到119车/53图，新增400帧抽样得到627车/264图。"
        if chinese
        else "KITTI measured car shape: three-seed means; MAE includes sample standard deviation. Original 80 sampled frames: 119 cars/53 images. New 400 sampled frames: 627 cars/264 images."
    )
    labels = (
        ["原模型", "无辅助", "额外道路", "真实"]
        if chinese
        else ["Original", "No aux.", "Extra road", "Real"]
    )
    header = (
        "方法 & 形状MAE/m & NMAE & 排序"
        if chinese
        else "Method & Shape MAE/m & NMAE & Order"
    )
    rows = []
    for data, label in (
        (old, "原80帧诊断" if chinese else "Original 80-frame diagnostic"),
        (new, "新增400帧确认" if chinese else "New 400-frame confirmation"),
    ):
        rows += [r"\multicolumn{4}{c}{" + label + r"} \\", r"\hline"]
        for source, name in zip(("base", "none", "vkitti", "real"), labels):
            r = data["results"][source]
            rows.append(
                f"{name} & ${r['mean_shape_mae_m']:.4f}\\pm{r['std_shape_mae_m']:.4f}$ & {r['normalized_shape_mae']:.4f} & {r['depth_order_accuracy']:.4f} "
                + r"\\"
            )
        rows.append(r"\hline")
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            "\\caption{" + caption + "}",
            r"\label{tab:kittiv12}",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrrr}",
            r"\hline",
            header + r" \\",
            r"\hline",
            *rows,
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def main():
    archive_paper()
    old = read("runs/reprojected_real_v12/kitti_diagnostic/final_analysis.json")
    new = read(ROOT / "final_analysis.json")
    assert read(ROOT / "verification.json")["verified"]
    for chinese, path in (
        (False, Path("manuscript/paper.tex")),
        (True, Path("manuscript/chinese/paper_zh.tex")),
    ):
        text = path.read_text(encoding="utf-8")
        if chinese:
            text = text.replace(
                "在KITTI实测车身点上，对齐模型相对两个匹配对照降低形状MAE达0.93\\%和0.87\\%，三个种子均改善。",
                "在模型固定后新增抽取的400张KITTI图像中，627个可评价车辆的形状MAE相对无辅助和额外道路对照分别下降1.01\\%和0.97\\%，三个种子均改善。",
            )
            setup_marker = "所有v8参数及融合比例在该核查前固定。"
            # Preserve the original pilot and explicitly separate the new cohort.
            addition = "\n在固定v12模型后，另从20个索引分段中各随机抽取20张图像，随机种子20261126，并排除原80张图像。新增400帧中有264张图像、627辆车和279410个实测点满足相同评价规则。读取新图像前记录模型哈希及确认条件，全程不再训练或调参。两个样本组分开报告，配对区间使用5000次图像聚类重采样。\n"
            if addition not in text:
                assert setup_marker in text
                text = text.replace(setup_marker, setup_marker + addition)
            heading = r"\subsection{真实道路实测点迁移}" + "\n"
            first = "原80帧KITTI诊断中，联合重投影的三种子形状MAE相对无辅助和额外道路分别下降0.93\\%和0.87\\%，每个种子均改善。所有模型参数和融合系数按Scene18选择。\n\n"
            confirmation = "新增400帧确认保持相同模型、掩码匹配及激光点评价规则。真实组MAE为0.310575米，无辅助为0.313737米，额外道路为0.313608米，分别改善1.01\\%和0.97\\%。三个种子均优于两种对照。真实组减去无辅助组的图像聚类95\\%区间为$[-0.004084,-0.002312]$米，减去额外道路为$[-0.003897,-0.002230]$米，通过预先固定的确认条件：两个对照的均值均改善、至少2/3种子改善且两项区间上界均小于零。表\\ref{tab:kittiv12}分别列出两组结果。\n"
            tail = "原始分辨率下，种子42的形状MAE为真实监督0.317182米、无辅助损失0.318092米、额外道路监督0.317741米。预测掩码下，对应为0.913131、0.912684和0.911462米，整图AbsRel未改善。对齐模型的留出扫描车辆NMAE为0.659908，对照为0.666631和0.663032；此前原始真实监督模型在扫描域保留了表\\ref{tab:realeval}中更大的收益。\n"
            text = text.replace(
                "KITTI实测车身形状在每个种子上均优于两个匹配对照，建立了可重复的真实道路车身形状迁移收益",
                "KITTI新增400帧确认中，车身形状误差相对两个匹配对照下降1.01\\%和0.97\\%，三个种子均改善，建立了可重复的真实道路车身形状迁移收益",
            )
        else:
            text = text.replace(
                "On measured KITTI car points, the aligned model reduces shape MAE by 0.93\\%\nand 0.87\\% against the two matched controls, improving in all three seeds.",
                "On 627 evaluable cars from 400 newly sampled KITTI frames after model freeze,\nshape MAE falls by 1.01\\% and 0.97\\% against no-auxiliary and extra-road\ncontrols, improving in all three seeds.",
            )
            setup_marker = "fusion coefficient are fixed before this audit."
            addition = "\nAfter freezing v12, we draw 20 images per each of 20 index strata with random\nseed 20261126, excluding the original 80 images. The additional 400 frames\nyield 627 cars, 264 images and 279410 laser points under the same eligibility\nrules. Model hashes and confirmation criteria precede new-image access; no\ntraining or tuning follows. We report the two cohorts separately and use\n5000 image-cluster paired bootstrap draws.\n"
            if addition not in text:
                assert setup_marker in text
                text = text.replace(setup_marker, setup_marker + addition)
            heading = r"\subsection{Measured Real-Road Transfer}" + "\n"
            first = "On the original 80-frame KITTI diagnostic, joint reprojection reduces\nthree-seed shape MAE by 0.93\\% against no auxiliary supervision and 0.87\\%\nagainst extra-road supervision, improving in every seed. All model parameters\nand fusion coefficients are selected on Scene18.\n\n"
            confirmation = "The additional 400-frame confirmation retains the models, mask matching and\nlaser-point scoring rules. Real supervision yields 0.310575 m, compared with\n0.313737 m for no auxiliary loss and 0.313608 m for extra-road supervision:\nreductions of 1.01\\% and 0.97\\%, respectively. All three seeds improve over\nboth controls. The image-cluster 95\\% intervals for real minus no auxiliary\nand real minus extra road are $[-0.004084,-0.002312]$ m and\n$[-0.003897,-0.002230]$ m. This meets the recorded confirmation rule: lower\nmean error, at least 2/3 improved seeds and an interval upper bound below zero\nfor each matched control. Table~\\ref{tab:kittiv12} separates the two cohorts.\n"
            tail = "At original resolution, seed-42 shape MAE is 0.317182 m for real supervision,\n0.318092 m for no auxiliary loss and 0.317741 m for extra-road supervision.\nWith predicted masks, values are 0.913131, 0.912684 and 0.911462 m. Full-image\nAbsRel does not improve. The aligned model's held-out scanner NMAE is 0.659908,\nagainst 0.666631 and 0.663032; the earlier raw-real model retains the larger\nscanner-domain gain in Table~\\ref{tab:realeval}.\n"
            text = text.replace(
                "Measured KITTI car shape improves against both matched controls in every seed.",
                "The new 400-frame KITTI confirmation lowers car-shape error by 1.01\\% and\n0.97\\% against the matched controls, improving in every seed.",
            )
            text = text.replace(
                "% Completed research draft: v12 three-seed and full-frame/real-road audits.",
                "% Research draft with frozen-model confirmation on 400 new KITTI frames.",
            )
        begin, end = "% BEGIN V12 KITTI\n", "% END V12 KITTI\n"
        start, stop = text.index(begin), text.index(end) + len(end)
        text = (
            text[:start]
            + begin
            + heading
            + first
            + confirmation
            + table(old, new, chinese)
            + tail
            + end
            + text[stop:]
        )
        path.write_text(text, encoding="utf-8")

    overview_path = Path("manuscript/中文概述.md")
    overview = overview_path.read_text(encoding="utf-8")
    start = overview.index("当前交付模型")
    stop = overview.index("\n\n虚拟道路", start)
    overview = (
        overview[:start]
        + "新增400帧KITTI确认已经完成，完全沿用第十二轮模型，不再训练或调参。其中264张图像包含627个可评价车辆实例、279410个激光点；与原80帧没有重叠。三种子形状MAE为0.310575米，优于无辅助0.313737米和额外道路0.313608米，分别改善1.01%和0.97%。三个种子全部改善，两项图像聚类95%配对区间均低于零，通过事先固定的确认条件。\n\n原80帧诊断得到119个车辆、53张图像、50250个激光点，真实组MAE为0.343655米，分别改善0.93%和0.87%。原诊断与新增确认分开报告。"
        + overview[stop:]
    )
    overview = overview.replace(
        "阅读：[中文全文]",
        "新增确认：[完整报告](../runs/kitti_confirmation_v13/实验报告_中文.md)、[结果图](../runs/kitti_confirmation_v13/confirmation_comparison.png)、[冻结协议](../runs/kitti_confirmation_v13/protocol.json)。\n\n阅读：[中文全文]",
    )
    overview_path.write_text(overview, encoding="utf-8")


if __name__ == "__main__":
    main()
