"""Export manuscript tables from the audited metrics, without rewriting prose."""

from pathlib import Path

from revision.common import RUN, read, write
from revision.evaluate import MAIN


def cell(summary, metric, digits):
    value = summary[metric]
    text = f"{value['mean']:.{digits}f}"
    if value["sample_sd"] is not None:
        text += r"\pm" + f"{value['sample_sd']:.{digits}f}"
    return "$" + text + "$"


def table(caption, label, header, rows, columns):
    lines = [r"\begin{table}[H]", r"\centering", r"\caption{" + caption + "}",
             r"\label{" + label + "}", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{" + columns + "}", r"\hline", " & ".join(header) + r" \\", r"\hline"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    current = Path("runs/selected_fusion_v20/paper_tables.json")
    if not current.exists():
        current = Path("runs/direct_v18/paper_tables.json")
    if not current.exists():
        current = Path("runs/residual_v17/paper_tables.json")
    if not current.exists():
        current = Path("runs/review_v16/paper_tables.json")
    record = read(current if current.exists() else RUN / "paper_tables.json")
    results = record["results"]
    weights = record.get("fusion_weights_real", dict(weak=.25, da=.25))
    metadata = {}
    for language in ("en", "zh"):
        zh = language == "zh"
        labels = dict(zip(MAIN, ["先验原始输出", "直接监督", r"$T_{\varnothing}$蒸馏", r"$T_\alpha$蒸馏", "角度+真实辅助"] if zh else
                          ["Prior", "Direct", r"$T_{\varnothing}$ KD", r"$T_\alpha$ KD", "Angle + real"]))
        folder = Path("manuscript/chinese/tables" if zh else "manuscript/tables")
        folder.mkdir(parents=True, exist_ok=True)
        for prior, title, label in (("weak", "ResNet-18", "weak-main"), ("da", "Depth Anything V2 Base", "strong-main")):
            rows = [[labels[method], *[cell(results[prior]["kitti_pred"][method], metric, digits) for metric, digits in
                    (("absolute_mae_m", 3), ("shape_mae_m", 4), ("mean_depth_mae_m", 3))]] for method in MAIN]
            caption = (f"{title}在KITTI评价集上的误差（米，均值$\\pm$样本标准差，三次细化训练）。" if zh else
                       f"{title} on KITTI (metres, mean$\\pm$sample SD over three refiner runs).")
            header = ["方法", "绝对MAE", "形状MAE", "均深度MAE"] if zh else ["Method", "Abs. MAE", "Shape MAE", "Mean-depth"]
            text = table(caption, "tab:" + label, header, rows, "lrrr")
            (folder / f"{label}.tex").write_text(text, encoding="utf-8")
            metadata["tab:"+label] = rows
        rows = []
        for prior, name in (("weak", "R18"), ("da", "DA")):
            for method in MAIN[1:]:
                rows.append([name, labels[method], cell(results[prior]["scene20_gt"][method], "shape_mae_m", 4),
                             cell(results[prior]["scene20_pred"][method], "shape_mae_m", 4)])
        caption = ("Scene20配对掩码来源对照（形状MAE，米，均值$\\pm$样本标准差）。R18为留出场景，DA为已见场景诊断；两种输入使用相同3287个车辆观测及参考像素。" if zh else
                   "Paired Scene20 mask-source control (shape MAE/m, mean$\\pm$sample SD). R18 is scene-held-out; DA is a seen-scene diagnostic. Both inputs use the same 3287 observations and reference pixels.")
        text = table(caption, "tab:mask-source", ["先验", "方法", "真值掩码", "预测掩码"] if zh else
                     ["Prior", "Method", "GT mask", "Pred. mask"], rows, "llrr")
        (folder / "mask-source.tex").write_text(text, encoding="utf-8")
        metadata["tab:mask-source"] = rows
        controls = ("angle", "aux_none", "aux_road", "raw", "real_no_angle", "real")
        names = ([r"$S_D$", "+主批次朝向头", "+额外道路形状", "+原始扫描", "去角标签+重投影", "+联合重投影"] if zh else
                 [r"$S_D$", "+ road view head", "+ extra road shapes", "+ raw scans", "No angle labels + real", "+ joint reprojection"])
        rows = [[name, cell(results["weak"]["kitti_pred"][kind], "shape_mae_m", 4),
                 cell(results["da"]["kitti_pred"][kind], "shape_mae_m", 4)] for kind, name in zip(controls, names)]
        caption = (f"KITTI辅助训练消融（形状MAE，米，均值$\\pm$样本标准差）。R18与DA的辅助权重分别为{weights['weak']:.2f}和{weights['da']:.2f}；同一先验各组共用权重，去角标签组使用无角度学生，其他组使用$S_D$。" if zh else
                   f"KITTI auxiliary ablations (shape MAE/m, mean$\\pm$sample SD). Auxiliary weights are {weights['weak']:.2f}/{weights['da']:.2f} for R18/DA, shared within each prior. The no-angle arm fuses with $S_{{\\varnothing}}$, and others with $S_D$.")
        text = table(caption, "tab:aux-controls", ["训练设置", "ResNet-18", "DA Base"] if zh else
                     ["Training setting", "ResNet-18", "DA Base"], rows, "lrr")
        (folder / "aux-controls.tex").write_text(text, encoding="utf-8")
        metadata["tab:aux-controls"] = rows
    write(current.parent / "table_rows.json" if current.exists() else RUN / "table_rows.json", metadata)


if __name__ == "__main__":
    main()
