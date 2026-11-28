# 数据目录

保留论文最终训练与评价使用的原始子集、标签、固定划分、采样点和当前缓存。

| 目录 | 用途 |
|---|---|
| `vkitti2_selected`、`manifests` | 选定场景的原始 RGB、深度、实例标签与划分 |
| `vkitti2_*_holdout` | 右相机、不同观测角和阴天等对照所需的原始图像与缓存 |
| `3drealcar_sample` | 实测 RGB-D、深度置信度、相机姿态等原始样本 |
| `realcar_v7`、`realcar_v9`、`realcar_shape_v8` | 真实车辆样本缓存与几何有效区域 |
| `canonical_shape_v9` | 坐标与有效性缓存；部分较早名称仍为最终几何流程依赖 |
| `reprojected_real_v12` | 已准备的联合 RGB-D 重投影辅助训练数据 |
| `vehicle_rois`、`depth_baseline_predictions` | 弱主干车辆块、深度标签及固定先验 |
| `kitti_real_evaluation`、`kitti_confirmation_v13` | 真实道路原始样本及固定激光评价采样 |
| `depth_anything_v14` | 强主干固定先验、车辆块和真实辅助数据 |
| `pretrained/depth_anything_v2` | 官方 Metric Small/Base 权重 |

Virtual KITTI 的四份完整下载归档已删除，选定的 RGB/深度/实例标签均已提取并保留。如以后扩展场景，可通过 `scripts/download_vkitti_archive.py` 重新下载。当前论文训练和评价不需要重新下载这些归档。

架构图素材: `figure_sources/network_architecture/evidence/` 保存现有推理数组、车辆图块和来源记录。
