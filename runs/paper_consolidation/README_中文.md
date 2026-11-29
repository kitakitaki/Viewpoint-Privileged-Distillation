# 正文实验精简与统一原图评价

本轮按用户要求，将正文实验收敛为两张表和两张同帧KITTI示例。没有重新训练或选择模型。

## 正文结果

- 每条基线保留五行：原始先验、直接监督、T₀蒸馏、Tα蒸馏、Tα蒸馏＋3DRealCar。
- 训练模型报告种子42、7、123各次评价结果的平均值；不对三次模型预测先做集成。
- 所有主表关闭共享距离模块，输出残差在原图车辆掩码内去均值，再加回先验并裁剪至0.1–80米。
- 表内同时报告Scene20和KITTI的绝对MAE及去均值形状MAE。
- 新增弱基线原图评价：Scene20真值掩码3942个车辆观测；KITTI预测掩码627个车辆观测。两组与DA既有评价的车辆顺序逐项一致。
- DA表复用既有dense_diagnostic、strong_evaluation及external中的固定结果。

## 数据与复现

统一表格与来源哈希：`paper_tables.json`，便于核对的数值：`paper_tables.csv`。弱基线逐车辆结果在`weak_dense/`和`weak_kitti/`，三次均值在`weak_summary.json`。

从项目根目录运行：

```powershell
& 'D:\Ananconda\envs\sdc-depth\python.exe' scripts/consolidate_paper_experiments.py all
& 'D:\Ananconda\envs\sdc-depth\python.exe' scripts/collect_concise_paper_tables.py
& 'D:\Ananconda\envs\sdc-depth\python.exe' scripts/plot_paper_baselines.py
```

原始实验JSON、固定划分与旧评分均保留。此前约3%的角度收益来自128×128图块评分，不能直接用作本轮原图评分的改善比例。

## 图与稿件

两图固定采用KITTI帧000321、同一辆车和相同Mask R-CNN原图掩码，使用第一组训练模型。均关闭共享距离修正。图中上排为RGB、先验深度与细化深度，下排为车辆放大图；保留方框和箭头，删除字母编号和颜色图例。每一对放大图共用颜色范围。

新增图的推理与绘制记录在`qualitative/`。中英文图片位于各稿件的`figures/qualitative_resnet18_*`和`qualitative_da_*`。

`source_before/`保留本轮开始前的人工稿。`revise_manuscripts.py`及`experiments_*.tex`记录本轮一次性正文修订，不应作为保存人工TeX时的自动生成程序。后续图表位置的调整直接保存在当前TeX中。
