"""Insert the same authoritative v12 result table into both manuscripts."""

import json
from pathlib import Path

ROOT = Path("runs/reprojected_real_v12")
BEGIN, END = "% BEGIN V12 CONFIRMATION\n", "% END V12 CONFIRMATION\n"


def table(data, chinese):
    labels = dict(
        val=("Validation", "验证"),
        view30right=("30-degree view", "30度相机"),
        overcast=("Overcast", "阴天"),
        test=("Left", "左相机"),
        right=("Right", "右相机"),
        view15right=("15-degree view", "15度相机"),
    )
    caption = (
        "第十二轮联合重投影：三种子平均形状MAE，单位米。30度相机与阴天为预留条件，其余道路条件为已有诊断。"
        if chinese
        else "Joint RGB-D reprojection (v12): three-seed mean shape MAE/m. The 30-degree view and overcast are reserved conditions; other road conditions are prior diagnostics."
    )
    header = (
        "条件 & 原模型 & 无辅助 & 额外道路 & 真实"
        if chinese
        else "Condition & Original & No aux. & Extra road & Real"
    )
    rows = [header + r" \\", r"\hline"]
    for split, names in labels.items():
        if split in data:
            numbers = [
                f"{data[split]['metrics'][source]['mean_shape_mae_m']:.6f}"
                for source in ("base", "none", "vkitti", "real")
            ]
            rows.append(" & ".join([names[int(chinese)], *numbers]) + r" \\")
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            "\\caption{" + caption + "}",
            r"\label{tab:reproject}",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrrrr}",
            r"\hline",
            *rows,
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def update(path, text, conclusion):
    content = path.read_text(encoding="utf-8")
    if BEGIN in content:
        start, end = content.index(BEGIN), content.index(END) + len(END)
        content = content[:start] + BEGIN + text + END + content[end:]
    else:
        marker = "\\begin{samepage}\n\\section{" + conclusion + "}"
        assert marker in content
        content = content.replace(marker, BEGIN + text + END + "\n" + marker)
    path.write_text(content, encoding="utf-8")


def main():
    results = json.loads((ROOT / "final_analysis.json").read_text(encoding="utf-8"))[
        "results"
    ]
    assert all(split in results for split in ("val", "view30right", "overcast"))
    metrics = results["val"]
    assert all(
        metrics["comparisons"][source]["improved_seeds"] == 3
        for source in ("none", "vkitti")
    )
    gain_none = 100 * metrics["comparisons"]["none"]["relative_reduction"]
    gain_road = 100 * metrics["comparisons"]["vkitti"]["relative_reduction"]
    english = r"\subsection{Camera-Aligned Confirmation}" + "\n"
    english += f"The joint RGB-D recipe is fixed before confirmation seeds 7 and 123. All nine matched branches finish 15 epochs. Real reprojection improves validation in every seed against both auxiliary controls, reducing three-seed mean MAE by {gain_none:.2f}\\% against no auxiliary loss and {gain_road:.2f}\\% against extra-road supervision. Table~\\ref{{tab:reproject}} reports the scored road conditions. In both reserved conditions, real supervision improves the original and extra-road models; no-auxiliary fusion retains a lower observation-weighted mean. Track-paired differences and seed-level results are archived for each condition.\n"
    chinese = r"\subsection{道路相机对齐方案复核}" + "\n"
    chinese += f"联合RGB-D方案在复核种子7和123之前固定，九个匹配分支均完成15轮。真实重投影在每个种子的验证集上均优于两个辅助对照，三个种子平均MAE相对无辅助损失下降{gain_none:.2f}\\%，相对额外道路监督下降{gain_road:.2f}\\%。表\\ref{{tab:reproject}}报告已评分道路条件。两项预留条件下，真实监督均改善原模型和额外道路模型，无辅助融合仍保持较低的观测等权平均误差。每个条件的轨迹配对差异和逐种子结果均已归档。\n"
    update(Path("manuscript/paper.tex"), english + table(results, False), "Conclusion")
    update(
        Path("manuscript/chinese/paper_zh.tex"), chinese + table(results, True), "结论"
    )


if __name__ == "__main__":
    main()
