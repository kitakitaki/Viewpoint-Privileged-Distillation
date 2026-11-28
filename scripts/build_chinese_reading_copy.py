"""Render the translated figure and derive the editable Chinese reading text."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def translated_figure():
    root = Path("runs/angle_distill_v5")
    results = json.loads((root / "final_analysis.json").read_text())
    teachers = json.loads((root / "teacher_results.json").read_text())
    font = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    family = font.get_name()
    with plt.rc_context({"font.family": family, "font.size": 8, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(2, 1, figsize=(3.25, 4.2))
        values = [[teachers[str(seed)][mode]["test"]["shape_mae_m"] for seed in (42, 7, 123)] for mode in ("B", "D")]
        axes[0].bar([0, 1], [np.mean(v) for v in values], yerr=[np.std(v, ddof=1) for v in values], capsize=3, color=["#5284a6", "#d67b33"])
        axes[0].set_xticks([0, 1], ["无角度教师", "真值角度教师"])
        axes[0].set_title("左相机：教师条件输入对照")
        x = np.arange(3)
        for offset, split, color, label in [(-.18, "test", "#5284a6", "左相机"), (.18, "right", "#d67b33", "右相机")]:
            stats = results["results"][split]["stats"]
            keys = ("baseline", "plain", "angle")
            axes[1].bar(x + offset, [stats[k]["mean"] for k in keys], width=.36, yerr=[stats[k]["std"] for k in keys], capsize=2, color=color, label=label)
        axes[1].set_xticks(x, ["直接监督", "B教师蒸馏", "D教师蒸馏"])
        axes[1].set_title("无角度输入的学生")
        axes[1].legend(frameon=False, fontsize=7, loc="upper right")
        for ax in axes:
            ax.set_ylabel("形状MAE（米）")
            ax.set_ylim(0, .44)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig("manuscript/figures/v5_teacher_student_zh.png", dpi=350)
        plt.close(fig)
        project_figure = Path("manuscript/chinese/figures/v5_teacher_student_zh.png")
        if project_figure.parent.exists():
            shutil.copyfile("manuscript/figures/v5_teacher_student_zh.png", project_figure)


def markdown_copy():
    source = Path("manuscript/chinese/paper_zh.tex").read_text(encoding="utf-8")
    body = source.split(r"\section{引言}", 1)[1]
    body = r"\section{引言}" + body.split(r"\begin{thebibliography}", 1)[0]
    references = {"cabon2020vkitti2": 1, "lopez2016distillation": 2, "du2025realcar": 3, "geiger2012kitti": 4, "he2016resnet": 5, "he2017maskrcnn": 6, "yang2024dav2": 7}
    body = re.sub(r"\\cite\{([^}]+)\}", lambda m: f"[{references[m[1]]}]", body)
    refs = {"tab:teachers": "1", "tab:students": "2", "tab:full": "3", "tab:realtransfer": "4", "tab:realeval": "5", "tab:reproject": "6", "tab:kittiv12": "7", "tab:externalv14": "8", "tab:strongv14": "9", "fig:transfer": "1", "sec:problem": "2"}
    figure_pattern = r"\\begin\{figure\*?\}(?:\[[^]]*\])?.*?\\end\{figure\*?\}"
    for number, match in enumerate(re.finditer(figure_pattern, source, re.S), 1):
        refs[re.search(r"\\label\{([^}]+)\}", match[0])[1]] = str(number)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: refs[m[1]], body)
    equation_count = 0
    def number_equation(match):
        nonlocal equation_count
        equation_count += 1
        return "\\[\n" + match[1].strip() + f"\\tag{{{equation_count}}}\n" + r"\]"
    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", number_equation, body, flags=re.S)
    # Pandoc does not resolve custom CCC title macros or figure/table references.
    # Resolve these small fixed pieces before converting the translated body.
    body = re.sub(r"\\begin\{table\}\[t\].*?\\end\{table\}", lambda m: table_markdown(m[0]), body, flags=re.S)
    def reading_figure(match):
        block = match[0]
        key = re.search(r"\\label\{([^}]+)\}", block)[1]
        path = re.search(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", block)[1]
        caption = re.search(r"\\caption\{(.*?)\}\s*\\label", block, re.S)[1]
        caption = re.sub(r"\s+", " ", caption).replace(r"\%", "%")
        marker = "CHINESEFIGURE" + refs[key]
        prefix = "" if path.endswith(".pdf") else "!"
        TABLES[marker] = f"\n\n{prefix}[图{refs[key]}：{caption}](chinese/{path})\n\n"
        return "\n\n" + marker + "\n\n"
    body = re.sub(figure_pattern, reading_figure, body, flags=re.S)
    with tempfile.TemporaryDirectory(prefix="ccc-reading-") as folder:
        temp = Path(folder) / "body.tex"
        temp.write_text(body, encoding="utf-8")
        converted = subprocess.run(["pandoc", str(temp), "--from=latex", "--to=markdown+tex_math_dollars+raw_html", "--wrap=none"], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    converted = re.sub(r"\$\$(.*?)\$\$", lambda m: "\n\n$$\n" + m[1].strip() + "\n$$\n\n", converted, flags=re.S)
    section = subsection = 0
    lines = []
    for line in converted.splitlines():
        if line.startswith("#"):
            line = re.sub(r"\s+\{#[^}]+\}$", "", line)
        if line.startswith("# "):
            section += 1
            subsection = 0
            line = f"## {section} " + line[2:]
        elif line.startswith("## "):
            subsection += 1
            line = f"### {section}.{subsection} " + line[3:]
        lines.append(line)
    converted = re.sub(r"\\\[(\d+(?:,\s*\d+)*)\\\]", r"[\1]", "\n".join(lines)) + "\n"
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S)[1].strip().replace(r"\%", "%")
    title = re.search(r"\\title\{([^}]+)\}", source)[1]
    author = re.search(r"\\author\{([^}]+)\}", source)[1]
    keywords = re.search(r"\\keywords\{([^}]+)\}", source)[1]
    header = f"# {title}\n\n作者：{author}\n\n> 本文以 `chinese/paper_zh.tex` 为中文写作主稿；此文件为阅读副本。\n\n## 摘要\n\n{abstract}\n\n**关键词：** {keywords}\n\n"
    bibliography = "\n## 参考文献\n\n[1] Y. Cabon, N. Murray, and M. Humenberger. Virtual KITTI 2. arXiv:2001.10773, 2020.\n\n[2] D. Lopez-Paz, L. Bottou, B. Schölkopf, and V. Vapnik. Unifying Distillation and Privileged Information. ICLR, 2016.\n"
    bibliography += "\n[3] X. Du, Y. Wang, H. Sun, et al. 3DRealCar: An In-the-wild RGB-D Car Dataset with 360-degree Views. ICCV, pp. 26488–26498, 2025.\n"
    bibliography += "\n[4] A. Geiger, P. Lenz, and R. Urtasun. Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite. CVPR, 2012.\n"
    bibliography += "\n[5] K. He, X. Zhang, S. Ren, and J. Sun. Deep Residual Learning for Image Recognition. CVPR, 2016.\n\n[6] K. He, G. Gkioxari, P. Dollár, and R. Girshick. Mask R-CNN. ICCV, 2017.\n"
    bibliography += "\n[7] L. Yang, B. Kang, Z. Huang, et al. Depth Anything V2. NeurIPS, 2024.\n"
    target = Path("manuscript/paper_zh.md")
    target.write_text(header + converted + bibliography, encoding="utf-8")
    english = Path("manuscript/paper.tex").read_text(encoding="utf-8")
    assert equation_count == len(re.findall(r"\\begin\{equation\}", english))


def table_markdown(tex):
    captions = {
        "tab:teachers": "表1：教师形状MAE，单位为米。B不输入角度，D接收真值角度。",
        "tab:students": "表2：选定学生的三个种子均值±样本标准差，单位为米。",
        "tab:full": "表3：种子42的原始分辨率形状MAE（米）与整图AbsRel；真值掩码837帧，预测掩码120帧。",
        "tab:realtransfer": "表4：原始真实监督v8融合，三个种子的平均形状MAE，单位为米。",
        "tab:realeval": "表5：原始真实监督v8的未见真实车辆形状，三种子均值±样本标准差。NMAE无量纲，排序为深度排序准确率。",
        "tab:reproject": "表6：第十二轮联合重投影，三种子平均形状MAE（米）。30度相机与阴天为预留条件，其余道路条件为已有诊断。",
        "tab:kittiv12": "表7：KITTI实测车身形状，三种子均值及样本标准差；原80帧抽样得到119车/53图，新增400帧抽样得到627车/264图。",
        "tab:externalv14": "表8：真实KITTI原图激光点比较，车辆实例等权，单位米；现有方案为三种子均值。",
        "tab:strongv14": "表9：冻结Depth Anything Base上的匹配细化，三种子平均；真实KITTI原图激光点。",
    }
    key = re.search(r"\\label\{([^}]+)\}", tex)[1]
    content = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", tex, re.S)[1]
    content = re.sub(r"\\shortstack\{([^}]+)\}", lambda m: m[1].replace(r"\\", " "), content)
    content = content.replace(r"\hline", "").strip()
    rows = [[cell.strip() for cell in row.split("&")] for row in content.split(r"\\") if row.strip()]
    for index, row in enumerate(rows):
        span = re.fullmatch(r"\\multicolumn\{(\d+)\}\{[^}]+\}\{([^}]+)\}", row[0])
        if span:
            rows[index] = [f"**{span[2]}**"] + [""] * (int(span[1]) - 1)
    lines = ["", captions[key], "", "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    # Keep the tables intact while Pandoc reads the surrounding LaTeX.
    placeholder = f"CHINESETABLE{list(captions).index(key)+1}"
    TABLES[placeholder] = "\n".join(lines) + "\n"
    return "\n\n" + placeholder + "\n\n"


TABLES = {}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-only", action="store_true", help="Update the reading text using the existing figures")
    args = parser.parse_args()
    if not args.text_only:
        translated_figure()
    markdown_copy()
    target = Path("manuscript/paper_zh.md")
    text = target.read_text(encoding="utf-8")
    for placeholder, table in TABLES.items():
        text = text.replace(placeholder, table)
    target.write_text(text, encoding="utf-8")
