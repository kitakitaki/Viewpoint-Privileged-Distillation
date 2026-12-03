# 代码入口

公共复现入口为根目录reproduce.py，完整流程见[复现说明](../docs/reproduction/REPRODUCE_zh.md)。
当前论文的评价、掩码对照、辅助消融与配对统计在revision目录，运行run current，读取tables --revision。
revision/review.py汇总教师验证与几何证据，并接入保留显式教师模式的DA去角辅助对照。
当前统一直接形状训练入口为revision/direct.py与revision/direct_aux.py；revision/direct_report.py导出教师验证、逐种子CSV及中文报告。
融合验证扫描由revision/fusion_grid.py完成，revision/selected_fusion.py将选定系数用于全部辅助组与Scene20掩码对照。论文曲线来源及英文版本由prepare_fusion_paper_figures.py维护。
下列版本号对应原始实现和历史实验，不需要逐一运行所有探索方案。公共流程只调度最终方案。

命令从项目根目录运行，研究环境为 `D:\Ananconda\envs\sdc-depth\python.exe`。
文件名中的版本号对应实验阶段；部分早期模块被最终流程导入，因此仍保留在本目录。

| 用途 | 入口 |
|---|---|
| 两条先验共用的形状教师、学生及辅助训练 | 根目录 `revision/direct.py`、`revision/direct_aux.py`，复用 `angle_distill_v5.py`、`train_feature_distill_v5.py`、`ray_shape_v8.py` |
| 英文或中文论文编译 | 使用标准 LaTeX 工具，见 `../docs/reproduction/LOCAL_WORKSPACE_zh.md` |
| 核对中英文稿结构 | `check_bilingual_paper.py` |
| ImageNet 路线：整图深度基线 | `train_depth_baseline.py` |
| 两条路线：B/D 教师、直接监督学生 | `angle_distill_v5.py`，DA输入适配见 `revision/direct.py` |
| ImageNet 路线：空间亲和关系蒸馏 | `train_feature_distill_v5.py` |
| 三种子蒸馏确认及分析 | `confirm_angle_distill_v5.py`、`analyze_angle_distill_v5.py` |
| 3DRealCar 相机几何、朝向与相对形状 | `audit_canonical_geometry_v9.py`、`derive_realcar_angles_v8.py`、`prepare_ray_shape_v8.py` |
| RGB-D 联合重投影与辅助训练 | `prepare_reprojected_real_v12.py`、`train_reprojected_real_v12.py` |
| 三种子真实数据确认及分析 | `confirm_reprojected_real_v12.py`、`analyze_reprojected_real_v12.py` |
| 弱主干最终整图推理 | 根目录 `reproduce.py infer --prior resnet18`，旧入口 `predict_fusion_v12.py` 仅供历史记录 |
| KITTI 固定评价样本及确认 | `kitti_confirmation_v13.py` |
| Depth Anything 官方模型与缓存 | `depth_anything_v14.py`、`prepare_depth_anything_v14.py` |
| 历史强主干残差网络及训练 | `strong_prior_network_v14.py`、`train_strong_prior_v14.py` |
| 强主干评价、真实数据与角度对照 | `evaluate_strong_prior_v14.py`、`evaluate_dense_strong_v14.py` |
| 强主干最终整图推理 | 根目录 `reproduce.py infer --prior da` |
| 总表数据提取 | `collect_experiment_master.py` |
| 总表 XLSX 导出 | `export_experiment_master.py` |
| 论文关键对比提取与 XLSX 导出 | `make_paper_key_comparisons.py` |
| 精简正文两张表的原图评价与数据汇总 | `consolidate_paper_experiments.py`、`collect_concise_paper_tables.py` |
| 两种深度基线在同一KITTI帧上的定性示例 | `plot_paper_baselines.py` |
| 整体架构图与U形子网络详图（中英文，仅输出 draw.io） | `draw_paper_architecture.py`（实现：`draw_architecture_drawio.py`） |
| 将当前 draw.io 文件直接导出为论文用矢量 PDF | `export_architecture_figures.py` |

当前论文的训练、评价配置和模型选择以 `runs/` 中保存的协议为准。
`archive/` 保存可供查阅的早期研究脚本，不作为当前运行入口。本机写作启动器、编辑器配置、论文批量改写和交付检查工具不纳入公开仓库。

整理时删除了旧实验的批量预测缓存。若某个绘图或旧评价入口需要 `shape_*.npy`，先用对应评价脚本重新生成；原有模型分数和训练日志保留。

中文 TeX 是人工编辑主稿。中文阅读副本与英文稿应随主稿同步维护。

架构图保存在 `results/network_architecture/`，只保留四个 `.drawio` 文件。中文为小五号宋体（SimSun，9 pt），英文和数字为 Times New Roman，标题同字号加粗。draw.io 画布按 96 dpi 设置，样式中的 12 px 对应实际 9 pt；HTML 文字同时显式指定 9 pt。图像已嵌入文件，模块和连线可单独编辑。

绘图输入保存在 `data/figure_sources/network_architecture/evidence/`，沿用既有推理结果，不重新训练。运行 `python scripts/draw_paper_architecture.py` 只生成 draw.io；内部校对可加 `--preview-dir <临时目录>`，预览不属于交付文件。

论文中的架构图由 `python scripts/export_architecture_figures.py` 从现有 draw.io 文件直接导出，保留手动编辑。导出使用本机 Chrome 与缓存的 mxGraph 4.2.2，PDF 写入对应中英文稿的 `figures/`；`manuscript/figures/architecture_exports.json` 记录源文件和导出文件哈希。更新图稿后先导出，再编译论文。

当前四指标车辆消融和400帧整图先验/最终对照由revision/standard_evaluation.py调度，revision/full_image.py执行部署合成，revision/depth_metrics.py定义标准指标；见[评价范围](../docs/reproduction/STANDARD_METRICS.md)。
