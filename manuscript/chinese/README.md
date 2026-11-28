# 中文写作入口

编辑 `paper_zh.tex`。从项目根目录双击 `打开中文写作.cmd`，会打开本文件夹的 VS Code 配置和 SumatraPDF 实时预览。

- `build/paper_zh.pdf`：保存 TeX 后由 XeLaTeX 自动更新的预览。
- `../论文中文版.pdf`：另行导出的阅读版本，不会在每次保存时自动覆盖。
- `../paper_zh.md`：完整中文阅读文本副本。
- `../中文概述.md`：简要概述。
- `../paper.tex`：英文投稿稿源文件。

中文 TeX 和英文稿独立编辑。整理目录时保留了原有正文。官方 `cccconf.cls` 未改动。

发布当前中文稿可在项目根目录运行：

```powershell
$env:Path = 'E:\Program Files\Git\usr\bin;' + $env:Path
& 'D:\Ananconda\envs\sdc-depth\python.exe' scripts/build_bilingual_paper.py build manuscript/chinese/paper_zh.tex --engine xelatex --timeout 180 --publish manuscript/论文中文版.pdf --overwrite
```
