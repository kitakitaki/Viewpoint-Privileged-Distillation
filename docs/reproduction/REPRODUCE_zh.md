# 复现说明

当前论文两条先验路线采用相同的直接形状细化器，训练见[DIRECT_SHAPE.md](DIRECT_SHAPE.md)，
固定评价协议见[AUDITED_REVISION.md](AUDITED_REVISION.md)。
环境及Virtual KITTI/3DRealCar准备沿用下文，训练主命令改为run current，表格回放追加--revision。

公共入口为根目录的reproduce.py，命令统一在仓库根目录运行。
完整阶段与输入输出见[英文说明](REPRODUCE.md)。

## 环境与工作目录

参考环境：Python 3.10、PyTorch 2.5.1、torchvision 0.20.1、CUDA 12.1，
RTX 4060 Laptop GPU。训练需要CUDA，表格回放只需标准Python，推理支持CPU。

    conda env create -f environment.yml
    conda activate viewpoint-depth
    python reproduce.py doctor
    python reproduce.py init --workspace workspaces/paper
    python reproduce.py list

也可按README从PyTorch CUDA 12.1源安装torch/torchvision，再安装requirements.txt。

独立目录只复制源码、固定划分和派生几何标签，不复制历史完成标记或旧缓存。
元数据副本中的Windows相对路径转换为跨平台路径，原始JSON不改写。
更新仓库代码后，创建新工作目录使用新代码，已有工作目录保留创建时的源码副本。

## 数据准备

Virtual KITTI 2使用官方2.0.3版RGB、depth、instanceSegmentation和textgt归档：

    python reproduce.py prepare-vkitti --workspace workspaces/paper --archives /path/to/vkitti-archives

命令复用已有归档、下载缺少的文件并提取清单中的帧，RGB/depth检查官方MD5。

从[3DRealCar作者下载页](https://xiaobiaodu.github.io/3drealcar/download.html)取得HQ200.zip：

    python reproduce.py prepare-realcar --workspace workspaces/paper --hq200 /path/to/HQ200.zip

只提取固定的28辆车、761组采集。缓存保留639个ROI；固定几何筛选得到18辆训练车466视图、
3辆验证车83视图和2辆测试车60视图。车身坐标与前向核对结果作为派生标签提供。
不需要旧的136 MB ZIP成员列表或本机临时下载链接。

KITTI可从官方公开S3镜像只读取选定ZIP成员：

    python reproduce.py prepare-kitti --workspace workspaces/paper --revision

已有四个官方object归档时，追加--archives /path/to/kitti-archives。
协议固定400帧，排除DA官方米制验证序列，评价保留540个车辆观测、228张有效图像和253947个激光点。
建议为工作目录预留约50 GB，完整原始归档另计。

## 训练、评价与汇总

    python reproduce.py run current --workspace workspaces/paper --dry-run
    python reproduce.py run current --workspace workspaces/paper
    python reproduce.py tables --revision --workspace workspaces/paper --output artifacts/new-tables

流程依次执行：弱深度基线、教师、学生、真实数据缓存及重投影、弱基线适配、
DA先验与缓存、固定KITTI准备、DA直接形状训练、101点融合验证扫描、各辅助组和两种掩码的原图评价、四张主表汇总和示例图。
模型、损失与指标复用原实验代码。种子为42、7、123，最初整图基线训练12轮，
教师、学生与适配分支采用保存的15轮方案。原文件名B/D对应论文无角度／角度教师。

可以选择阶段继续运行：

    python reproduce.py run direct-prepare direct selected-fusion standard-metrics --workspace workspaces/paper

弱训练阶段重复运行会重新训练，应从下一个未完成阶段继续。
强分支会跳过新目录中已实际完成的训练。源码在工作目录中固定，新实验使用新目录。

训练实现还会生成匹配辅助对照，主表只取保持均值（a=0）的
四类学生与原基线。融合为(1−η)×主学生+η×真实适配学生；以0.01间隔在Scene18验证集扫描0至1，
三个种子平均形状MAE选择ResNet-18的η=0.37、DA的η=0.44。同一先验各辅助组共用该值。
DA源码固定到a561b849ebae10a6f5ef49e26c83cbbcd36c71bf，官方权重检查SHA256。
DA官方米制训练包含Scene18/Scene20，虚拟结果用于域内诊断，KITTI用于真实道路比较。

## 查看归档结果

    python reproduce.py tables --revision --output artifacts/reported-tables

不需数据集、GPU或PyTorch，输出论文已报告的三类KITTI指标与CSV。完整五张表的数据记录在runs/standard_metrics_v21。
这用于查看保存的结果，完整训练复现使用前述流程。
三类MAE先在每车有效参考位置上计算，再对实例等权平均，最后对三次训练求均值并报告样本标准差。
形状MAE在评分前分别对预测和真值去均值。

## RGB推理与检查

无需训练时，可从[Release v1.0.0](https://github.com/kitakitaki/Viewpoint-Privileged-Distillation/releases/tag/v1.0.0)
下载权重并解压到weights目录。每条路线提供42、7、123三个种子，默认使用42；
ResNet-18包还包含整图深度主干。以下命令不需要训练工作区和数据集：

    python reproduce.py infer --prior resnet18 --weights weights/vpd-resnet18-v1.0.0 --image /path/to/image.png --output artifacts/weak-demo
    python reproduce.py infer --prior da --weights weights/vpd-da-v1.0.0 --image /path/to/image.png --output artifacts/da-demo

入口会核对权重SHA256，首次使用时从官方来源下载Mask R-CNN与DA Base权重。
使用其他种子时添加--seed 7或--seed 123；详见[模型说明](../releases/MODEL_CARD.md)。
原创代码采用MIT许可，发布权重采用CC BY-NC-SA 3.0许可。

使用自行训练的模型时，沿用工作区入口：

    python reproduce.py infer --workspace workspaces/paper --prior resnet18 --image /path/to/image.png --output artifacts/weak-demo
    python reproduce.py infer --workspace workspaces/paper --prior da --image /path/to/image.png --output artifacts/da-demo

输入只需RGB，输出比较图、整图先验与最终深度、车辆掩码、子网络中间结果和检查点哈希。
默认关闭共享距离，残差在原图掩码内去均值，背景保留先验。可加--device cpu。
两个学生直接预测去均值形状，以融合形状减去先验形状得到回填残差。
推理不读取真值深度、角度或标定，不运行角度预测器和重投影器。
自训练权重由训练命令生成；发布权重通过Release分发，不作为Git对象提交。

    python -m unittest discover -s tests -v
    python reproduction/smoke.py --workspace workspaces/paper

前者检查公共入口、固定元数据与ZIP提取，只需标准Python。
后者安装训练依赖后即可做合成输入的模型前向/反向检查，不需数据和预训练权重。
新训练可能因硬件与后端不同产生数值差异。

最新指标范围与复现入口见[四指标与整图评价说明](STANDARD_METRICS.md)。

排除与虚拟场景同源的序列及按车辆距离分组的复算方法见[KITTI 分组分析](../../runs/kitti_subgroups/README.md)。
