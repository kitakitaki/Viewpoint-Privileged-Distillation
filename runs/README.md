# 实验结果索引

当前正文四指标车辆消融与整图先验/最终对照位于[standard_metrics_v21/paper_tables.json](standard_metrics_v21/paper_tables.json)，
教师统计见[selected_fusion_v20/teacher_evidence.json](selected_fusion_v20/teacher_evidence.json)，
完整说明见[当前评价报告](standard_metrics_v21/README_中文.md)。
几何核对和DA去角辅助对照的来源见[归档证据](review_v16/review_evidence.json)。
revision_v15保留固定评价集与原始统计记录，paper_consolidation保留早期结果。
使用根目录reproduce.py tables --revision查看当前表格，或在独立工作目录中运行run current重新训练与评价。

各阶段的原始 JSON/JSONL 保持原路径和原字节，便于从总表追溯。

输出融合系数的101点验证扫描见[fusion_grid_v19](fusion_grid_v19/README_中文.md)：
ResNet-18与DA的真实适配学生权重分别选为0.37和0.44，另报告固定权重后的KITTI结果。
该记录独立保存，复现与显式推理参数见[FUSION_GRID.md](../docs/reproduction/FUSION_GRID.md)。

| 目录 | 内容与当前用途 |
|---|---|
| `kitti_subgroups` | 排除与虚拟场景同源的实车序列后的配对比较及按距离分组的误差；[复算说明](kitti_subgroups/README.md) |
| `standard_metrics_v21` | 当前四指标车辆消融；400帧整图先验/最终对照、完整参考与源码哈希 |
| `selected_fusion_v20` | 验证选定权重后的全部辅助组、两种Scene20掩码、配对区间及示例 |
| `fusion_grid_v19` | 101点Scene18验证扫描与固定选择后的KITTI评价 |
| `direct_v18` | 两条先验共用直接形状训练方案；DA 30次训练、教师验证、模型索引与原始固定权重记录 |
| `residual_v17` | 历史统一残差实验；原始训练、指标和源码快照保持不变 |
| `depth_baseline_v1` | ImageNet 初始化的 ResNet-18 整图深度基线及 `best.pt` |
| `mean_offset_v1` | 弱主干共享整车距离修正模型 |
| `angle_distill_v5` | 核心 B/D 教师、直接监督/B 蒸馏/D 蒸馏学生，三种子结果及最终权重 |
| `angle_distill_v6` | 额外相机条件确认 |
| `realcar_shape_v8` | 原始真实相对形状辅助训练及固定融合；论文仍使用其中对照 |
| `canonical_shape_v9` | 真实车辆几何审计与车辆尺度信息；最终数据准备仍依赖这些记录 |
| `height_aligned_v11` | 高度校正及 v12 复用的种子 42 匹配对照权重 |
| `reprojected_real_v12` | 最终 RGB-D 重投影路线，三种子训练、评价和导出推理模型 |
| `kitti_real_evaluation`、`real_shape_evaluation` | 早期真实道路诊断与扫描车辆评价 |
| `kitti_confirmation_v13` | 新增 400 帧对应的固定车辆/激光点确认结果 |
| `depth_anything_v14` | 官方通用深度比较、匹配细化、共享距离对照、最终报告与导出模型 |

优先阅读：

- `depth_anything_v14/完整报告_中文.md`
- `reprojected_real_v12/README_reproduce_中文.md`
- `reprojected_real_v12/实验报告_中文.md`
- `angle_distill_v5/实验报告_中文.md`

最终推理权重：

- 弱主干：`angle_distill_v5/student_warpD_f0.5_l0.1_seed{42,7,123}_initB_flip/best.pt`，以及`reprojected_real_v12`中对应种子的真实辅助学生；验证选择的融合比例为0.63/0.37，加载时保留五个部署输入通道。
- 强主干：`direct_v18/da/student_warpD_f0.5_l0.1_seed{42,7,123}_initB_flip/best.pt`，真实辅助学生的完整路径见`direct_v18/auxiliary_index.json`中的`real`项；验证选择的融合比例为0.56/0.44。
- 主实验与推理默认关闭共享距离修正。权重由训练生成，不作为Git对象提供。

其他早期目录保留指标、逐轮历史及数据来源记录。未采用的旧权重、重复整批预测数组、旧论文截图已清理，详细清单见 `../docs/cleanup/`。历史 JSON 中记载的旧绝对路径与文件哈希代表当时的运行记录，未批量改写。
