# 复现说明

当前论文两条先验路线采用相同的残差细化器，训练见[MATCHED_RESIDUAL.md](MATCHED_RESIDUAL.md)，
固定评价协议见[AUDITED_REVISION.md](AUDITED_REVISION.md)。
环境及Virtual KITTI/3DRealCar准备沿用下文，训练主命令改为run current，表格回放追加--revision。
下文原627个KITTI观测的协议保留作历史记录，不再是正文主结果。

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
论文辅助依赖另见requirements-paper.txt。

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

    python reproduce.py prepare-kitti --workspace workspaces/paper

已有四个官方object归档时，追加--archives /path/to/kitti-archives。
协议固定400帧，评价保留627个车辆观测、264张有效图像和279410个激光点。
建议为工作目录预留约50 GB，完整原始归档另计。

## 训练、评价与汇总

    python reproduce.py run all --workspace workspaces/paper --dry-run
    python reproduce.py run all --workspace workspaces/paper
    python reproduce.py tables --workspace workspaces/paper --output artifacts/new-tables

流程依次执行：弱深度基线、教师、学生、真实数据缓存及重投影、弱基线适配、
KITTI准备、DA先验与缓存、强基线训练、两类原图评价和主表汇总。
模型、损失与指标复用原实验代码。种子为42、7、123，最初整图基线训练12轮，
教师、学生与适配分支采用保存的15轮方案。原文件名B/D对应论文T₀/Tα。

可以选择阶段继续运行：

    python reproduce.py run da-cache real-reproject-da da-train --workspace workspaces/paper

弱训练阶段重复运行会重新训练，应从下一个未完成阶段继续。
强分支会跳过新目录中已实际完成的训练。源码在工作目录中固定，新实验使用新目录。

强训练实现还会生成匹配辅助对照与共享距离扩展，主表只取保持均值（a=0）的
四类学生与原基线。融合比例0.75/0.25。
DA源码固定到a561b849ebae10a6f5ef49e26c83cbbcd36c71bf，官方权重检查SHA256。
DA官方米制训练包含Scene18/Scene20，虚拟结果用于域内诊断，KITTI用于真实道路比较。

## 查看归档结果

    python reproduce.py tables --output artifacts/reported-tables

不需数据集、GPU或PyTorch，输出论文已报告的两张表与CSV。
这用于查看保存的结果，完整训练复现使用前述流程。
两项MAE先在每车有效参考位置上平均，再对实例等权平均，最后对三次训练求均值。
形状MAE在评分前分别对预测和真值去均值。

## RGB推理与检查

    python reproduce.py infer --workspace workspaces/paper --prior resnet18 --image /path/to/image.png --output artifacts/weak-demo
    python reproduce.py infer --workspace workspaces/paper --prior da --image /path/to/image.png --output artifacts/da-demo

输入只需RGB，输出比较图、整图先验与最终深度、车辆掩码、子网络中间结果和检查点哈希。
默认关闭共享距离，残差在原图掩码内去均值，背景保留先验。可加--device cpu。
推理不读取真值深度、角度或标定，不运行角度预测器和重投影器。
自训练权重由训练命令生成，不作为Git对象提交。

    python -m unittest discover -s tests -v
    python reproduction/smoke.py --workspace workspaces/paper

前者检查公共入口、固定元数据与ZIP提取，只需标准Python。
后者安装训练依赖后即可做合成输入的模型前向/反向检查，不需数据和预训练权重。
新训练可能因硬件与后端不同产生数值差异。
