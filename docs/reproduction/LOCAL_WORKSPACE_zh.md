# 论文编辑与本地工作区

训练与复现统一使用 [中文复现说明](REPRODUCE_zh.md)。本页只说明论文编辑。

中文主稿是 [paper_zh.tex](../../manuscript/chinese/paper_zh.tex)，英文主稿是
[paper.tex](../../manuscript/paper.tex)。中文主稿包含作者人工修改，不要用英文稿覆盖它。
[中文概述](../../manuscript/中文概述.md) 和
[中文阅读副本](../../manuscript/paper_zh.md) 用于阅读和理解。

安装带有 latexmk、pdfLaTeX 和 XeLaTeX 的 TeX 发行版后，在各自主稿目录编译：

    cd manuscript
    latexmk -pdf -interaction=nonstopmode -outdir=build paper.tex

    cd chinese
    latexmk -xelatex -interaction=nonstopmode -outdir=build paper_zh.tex

预览对应 build 目录中的 PDF。SumatraPDF 支持外部文件变化时自动刷新；在编辑器
保存后由 LaTeX 扩展触发编译，即可边编辑边预览。完整编译会处理公式、图表与文献编号。

根目录 [paper_en.pdf](../../paper_en.pdf) 和
[论文中文版.pdf](../../manuscript/论文中文版.pdf) 是交付副本。
原始网络示意图保存在 [results/network_architecture](../../results/network_architecture)，
论文引用其导出的 PDF。训练不依赖 LaTeX、SumatraPDF、draw.io 或作者的 AI 工具。

当前主表来自 [paper_tables.json](../../runs/revision_v15/paper_tables.json)，表格TeX由
revision/tables.py导出至两份论文各自的tables目录。
运行下列命令核对两种语言中的公式、表格数值、引用与图文件：

    python scripts/check_bilingual_paper.py

scripts/archive 保存早期研究实现，不是当前复现入口。本机写作启动器、编辑器配置和
改稿工具由 .gitignore 排除；本地仍可使用，公开论文源码用上述标准命令即可编译。
