# 数据目录

公开仓库提供固定划分、样本清单和派生的几何与评价元数据。下表说明准备数据后的本地目录。逐车激光参考深度摘要见 [kitti_reference_depths.csv](manifests/kitti_reference_depths.csv)。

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

原始图像、点云、逐帧 KITTI 标签与标定通过官方数据源准备。下载及校验步骤见[复现说明](../docs/reproduction/REPRODUCE_zh.md)。
