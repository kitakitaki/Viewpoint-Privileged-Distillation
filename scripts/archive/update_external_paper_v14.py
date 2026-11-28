"""Insert the raw-metric external comparison in both paper languages."""

import hashlib
from pathlib import Path
import shutil

from depth_anything_v14 import ROOT, read, write


def main():
    archive = ROOT / "paper_before_v14"
    if not (archive / "manifest.json").exists():
        hashes = {}
        for name in (
            "paper.tex",
            "chinese/paper_zh.tex",
            "paper_zh.md",
            "中文概述.md",
            "论文中文版.pdf",
            "论文中文版.build.json",
            "chinese/translation_check.json",
            "build/paper.pdf",
            "build/paper.build.json",
        ):
            source = Path("manuscript") / name
            target = archive / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        write(archive / "manifest.json", hashes)
    result = read(ROOT / "external/final_analysis.json")
    for chinese, path in (
        (False, Path("manuscript/paper.tex")),
        (True, Path("manuscript/chinese/paper_zh.tex")),
    ):
        text = path.read_text(encoding="utf-8")
        if chinese:
            section = "\\subsection{通用米制深度模型对比}\n在相同627辆车的原图激光像素处，补充Depth Anything V2\\cite{yang2024dav2}室外米制Small和Base的直接比较。全程不以测试真值拟合尺度或偏移；所有车辆和实测点保持一致。现有方案按部署流程插值回填残差并平均三个种子。该原分辨率评分与表\\ref{tab:kittiv12}的图块形状采样分别报告。\n"
            caption = (
                "真实KITTI原图激光点比较，车辆实例等权，单位米。现有方案为三种子均值。"
            )
            header = "模型 & 绝对MAE & 形状MAE & 距离误差"
            labels = ["原DepthNet", "现有方案", "DA-V2 Small", "DA-V2 Base"]
            tail = "Base的车辆绝对MAE低于现有方案，现有方案的车身形状MAE更低。官方室外模型使用Virtual KITTI 2训练，公开清单包含Scene18和Scene20；因此虚拟场景结果作为域内诊断，真实KITTI作为主要外部对比。\n"
            marker = "\\begin{samepage}\n\\section{结论}"
        else:
            section = "\\subsection{External Metric-Depth Models}\nWe compare the official outdoor metric Small and Base models of Depth Anything V2\\cite{yang2024dav2} at the same native-image laser pixels of all 627 cars. No test-GT scale or shift fitting is used. Our existing pipeline interpolates and pastes its residual at deployment resolution, averaged over three seeds. This native-pixel comparison is reported separately from the crop-shape sampling in Table~\\ref{tab:kittiv12}.\n"
            caption = "Native KITTI laser-pixel comparison, instance-equal errors in metres. Our existing pipeline is averaged over three seeds."
            header = "Model & Abs. MAE & Shape MAE & Mean error"
            labels = [
                "Original DepthNet",
                "Existing pipeline",
                "DA-V2 Small",
                "DA-V2 Base",
            ]
            tail = "Base has lower vehicle absolute MAE, while our existing pipeline has lower centered shape MAE. The official outdoor model is trained on Virtual KITTI 2, with Scene18 and Scene20 in its public training list. Virtual-scene scores are therefore in-domain diagnostics; real KITTI supplies the principal external comparison.\n"
            marker = "\\begin{samepage}\n\\section{Conclusion}"
        table = [
            r"\begin{table}[t]",
            r"\centering",
            "\\caption{" + caption + "}",
            r"\label{tab:externalv14}",
            r"\small",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{lrrr}",
            r"\hline",
            header + r" \\",
            r"\hline",
        ]
        for key, label in zip(("current", "ours_v12", "vits", "vitb"), labels):
            r = result[key]
            table.append(
                f"{label} & {r['absolute_mae_m']:.6f} & {r['shape_mae_m']:.6f} & {r['mean_distance_error_m']:.6f} "
                + r"\\"
            )
        table += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
        begin, end = "% BEGIN V14 EXTERNAL\n", "% END V14 EXTERNAL\n"
        block = begin + section + "\n".join(table) + tail + end
        if begin in text:
            start, stop = text.index(begin), text.index(end) + len(end)
            text = text[:start] + block + text[stop:]
        else:
            assert marker in text
            text = text.replace(marker, block + "\n" + marker)
        if r"\bibitem{yang2024dav2}" not in text:
            reference = "\\bibitem{yang2024dav2}\nL. Yang, B. Kang, Z. Huang, et al., Depth Anything V2,\nin \\emph{NeurIPS}, 2024.\n"
            text = text.replace(
                r"\end{thebibliography}", reference + r"\end{thebibliography}"
            )
        path.write_text(text, encoding="utf-8")
    overview = Path("manuscript/中文概述.md")
    text = overview.read_text(encoding="utf-8")
    addition = "\n## 通用深度模型外部比较\n\n同一627车的原图激光点比较，当前完整方案绝对MAE为2.549877米、形状MAE为0.330036米；Depth Anything V2 Metric Base为2.144031米、1.288819米。通用模型的整体距离更准，当前细化方案的车身起伏更准。原图残差回填与此前图块直接采样评分分开报告。正在重新训练基于冻结Base的匹配细化分支。详见[外部比较报告](../runs/depth_anything_v14/阶段报告_中文.md)。\n"
    if "## 通用深度模型外部比较" not in text:
        overview.write_text(text + addition, encoding="utf-8")


if __name__ == "__main__":
    main()
