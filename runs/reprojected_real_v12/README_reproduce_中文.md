# 成果与复现说明

当前交付对应第十二轮联合RGB-D重投影。KITTI实测车身点上，三个独立训练种子均优于原学生、无辅助融合和额外道路融合；虚拟道路测试仍由无辅助融合取得较低平均误差。全部结果见[完整报告](实验报告_中文.md)。

## 直接推理

在项目根目录打开PowerShell：

```powershell
Set-Location -LiteralPath 'D:\projects3\科研\ccc2027_sdc_depth'
$researchPython = 'D:\Ananconda\envs\sdc-depth\python.exe'
& $researchPython scripts/predict_fusion_v12.py --checkpoint runs/reprojected_real_v12/frozen_fusion/real_seed42/depth_only.pt --image data/vkitti2_selected/Scene18/clone/frames/rgb/Camera_0/rgb_00097.jpg --output runs/reprojected_real_v12/rgb_only_demo --device cuda
& $researchPython scripts/plot_fusion_intermediates_v8.py --root runs/reprojected_real_v12/rgb_only_demo
```

`--image`可换成自己的RGB图片，`--output`指定保存目录；没有GPU时使用`--device cpu`。输入不需要深度、掩码、角度或相机标定文件。

实际顺序是：冻结ResNet-18深度主干预测D0；冻结COCO Mask R-CNN预测类别、框与掩码；导出的两个五通道学生分别预测车内形状并按0.75／0.25融合；冻结MeanOffsetNet预测整车距离偏移；仅在车辆掩码内合成深度。推理输出包含整图深度、掩码、逐车原始形状、新分支形状、加权贡献和距离偏移。训练角度头、形状辅助头与点渲染器均不运行。

推理需要本地的冻结深度、距离偏移、实例分割权重，以及完整的`depth_only.pt`。该导出文件已包含两个学生的全部形状参数。

## 复核冻结模型的数值

```powershell
& $researchPython scripts/evaluate_reprojected_real_v12.py --diagnostics
& $researchPython scripts/analyze_reprojected_real_v12.py
& $researchPython scripts/evaluate_kitti_v12.py
& $researchPython scripts/evaluate_real_shape_v12.py
& $researchPython scripts/evaluate_full_v12.py frames
& $researchPython scripts/evaluate_full_v12.py predicted
```

这些命令使用已保存的同一批图像、掩码与实测点，重新计算冻结模型的评价结果。训练源代码及选择协议由`confirmation_protocol.json`和`frozen_sources/`记录，独立训练种子为42、7、123，每组均15轮。`confirmation_training_audit.json`包含各检查点哈希与选定轮次。

## 数据与训练入口

- 原始3DRealCar：`data/3drealcar_sample/HQ200/`，RGB、光轴扫描深度、置信图与ARKit相机位姿。
- 扩展缓存：`data/realcar_v9/`；车身坐标与有效像素：`data/canonical_shape_v9/`。
- 联合重投影缓存：`data/reprojected_real_v12/`，18辆训练车、466视图；处理入口`scripts/prepare_reprojected_real_v12.py`。
- 首轮训练：`scripts/train_reprojected_real_v12.py`；其匹配对照位于`runs/height_aligned_v11/level/`。
- 复核训练：`scripts/confirm_reprojected_real_v12.py`；三种子采用固定0.25融合，超参数见协议。
- 新相机／天气参考：`data/vkitti2_view30right_holdout/`与`data/vkitti2_overcast_holdout/`。
- KITTI实测点及采样网格：`runs/kitti_real_evaluation/vehicles.json`引用的本地NPZ。

当前命令用于冻结结果的复核。所有独立训练日志和源代码均已归档；重新训练时使用新的运行目录保存新结果。原始真实预训练、坐标辅助等早期方案的失败结果保留在第七至十一轮报告中。

KITTI结果为稀疏实测车身形状误差；两个预留虚拟条件来自同一Scene20。扫描数据的60个测试视图来自2辆独立车辆。整图AbsRel未改善，这些范围均在论文中明确报告。
