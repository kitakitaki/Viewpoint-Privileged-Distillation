# CCC 2027：车辆深度形状与观测角特权蒸馏

项目研究：训练时利用车辆观测角和多视角真实 RGB-D 数据，改善车辆可见表面的深度形状。最终学生推理使用 RGB、先验深度和车辆掩码。项目同时保留 ImageNet 初始化深度基线与 Depth Anything V2 Metric Base 两条路线的训练、消融和真实道路评价记录。

## 写作与阅读

| 要做的事 | 文件或入口 |
|---|---|
| **手动修改中文论文** | [manuscript/chinese/paper_zh.tex](manuscript/chinese/paper_zh.tex) |
| 打开中文编辑器和实时预览 | 双击根目录 `打开中文写作.cmd` |
| 中文实时预览 PDF | [manuscript/chinese/build/paper_zh.pdf](manuscript/chinese/build/paper_zh.pdf) |
| 中文已导出阅读版 | [manuscript/论文中文版.pdf](manuscript/论文中文版.pdf) |
| 英文论文源文件 | [manuscript/paper.tex](manuscript/paper.tex) |
| 英文已导出阅读版 | [paper_en.pdf](paper_en.pdf) |
| 打开英文编辑器和实时预览 | 双击根目录 `打开英文写作.cmd` |
| 中文概述 | [manuscript/中文概述.md](manuscript/中文概述.md) |
| 完整中文阅读文本 | [manuscript/paper_zh.md](manuscript/paper_zh.md) |
| 面向初学者的详细讲解 | [docs/explanations/车辆深度论文通俗说明.md](docs/explanations/车辆深度论文通俗说明.md) |
| 论文关键对比 | [results/tables/论文关键对比.xlsx](results/tables/论文关键对比.xlsx) |
| 完整实验总表 | [results/tables/全部实验总表_补全版.xlsx](results/tables/全部实验总表_补全版.xlsx) |

中文与英文 TeX 是两个独立工作稿。保存中文 TeX 后，LaTeX Workshop 通过 XeLaTeX 更新 `chinese/build/paper_zh.pdf`；编辑英文稿使用 pdfLaTeX。写作启动器会打开相应文件夹，使该文件夹的 VS Code 配置生效，并打开 SumatraPDF。独立的中文 Markdown、概述和已导出阅读 PDF 需要另行更新。

## 目录分工

| 目录 | 内容 |
|---|---|
| `manuscript/` | 中英文论文、图、阅读副本及编译配置 |
| `results/tables/` | 汇总表、CSV 与来源校验记录 |
| `docs/` | 通俗讲解、历史计划、阶段报告及整理清单 |
| `scripts/` | 当前训练、评价、推理与构建代码；[入口索引](scripts/README.md) |
| `runs/` | 原始实验数据、日志、模型权重及最终报告；[结果索引](runs/README.md) |
| `data/` | 固定训练/评价子集、真实标签、当前缓存及预训练权重；[数据索引](data/README.md) |
| `third_party/` | 固定版本的 Depth Anything V2 官方代码 |
| `references/` | 参考资料和数据示例 |
| `templates/`、`.template-seed/` | 用于来源校验的模板源 |

## 当前结果与复现入口

核心蒸馏结果在 `runs/angle_distill_v5/`。真实 RGB-D 重投影与三种子确认在 `runs/reprojected_real_v12/`；对应新增 KITTI 样本评价在 `runs/kitti_confirmation_v13/`。强主干匹配实验、官方通用深度对比与全部结论见 [v14 完整报告](runs/depth_anything_v14/完整报告_中文.md)。

所有命令从本项目根目录运行，研究 Python 环境为 `D:\Ananconda\envs\sdc-depth\python.exe`。下列推理示例读取 RGB，运行基础深度、车辆分割和已导出的细化网络：

```powershell
& 'D:\Ananconda\envs\sdc-depth\python.exe' scripts/predict_strong_prior_v14.py --image data/kitti_confirmation_v13/training/image_2/000009.png --output runs/depth_anything_v14/rgb_only_demo
```

弱主干最终版本使用 `scripts/predict_fusion_v12.py`。训练、匹配对照与评估以各阶段保存的协议为准；整理没有修改原始实验 JSON/JSONL，也没有重新训练模型。

手动导出当前中文 PDF：

```powershell
$env:Path = 'E:\Program Files\Git\usr\bin;' + $env:Path
& 'D:\Ananconda\envs\sdc-depth\python.exe' scripts/build_bilingual_paper.py build manuscript/chinese/paper_zh.tex --engine xelatex --timeout 180 --publish manuscript/论文中文版.pdf --overwrite
```

2026-11-28 已将原 `ccc2027_sdc_depth` 整理并更名为 `CCC2027_VehicleDepth`。清理了重复下载归档、废弃权重、旧预测缓存和临时构建产物；详细记录见 [整理说明](docs/cleanup/整理说明.md)。

## Git 版本管理

远程仓库：[Viewpoint-Privileged-Distillation](https://github.com/kitakitaki/Viewpoint-Privileged-Distillation)，默认分支为 `main`。

Git 跟踪代码、中英文论文、draw.io 架构图、结果表、实验指标与划分元数据。数据集图像、模型权重、张量缓存、下载归档和编辑器临时文件由 `.gitignore` 排除，保留在本机。原始实验记录与官方 LaTeX 模板不做换行转换，以保留来源哈希。

保存修改并同步到远程：

```powershell
git status
git add -A
git commit -m "Describe the changes"
git push -u origin main
```
