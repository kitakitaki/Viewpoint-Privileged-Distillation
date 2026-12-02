# 验证选择的实例形状融合

两支学生先独立训练并固定检查点，再用Scene18的995个验证车辆图块扫描η∈{0,0.01,…,1}。每条先验按三个种子的平均形状MAE选择一个系数：ResNet-18为0.37、DA为0.44。融合为(1−η)s₀+ηsR。验证曲线见[完整网格](../fusion_grid_v19/grid.csv)。KITTI仅用于固定系数后的评价。

同一先验的全部辅助对照使用同一系数；相同KITTI车辆、预测掩码和激光像素，Scene20两种掩码也保持原配对。核心对照与教师使用原始记录，原始文件不改写。训练协议、模型索引与教师证据来源见[direct_v18](../direct_v18/README_中文.md)。

- [完整均值、样本标准差与配对统计](paper_tables.json)
- [逐种子CSV](per_seed_metrics.csv)
- [全部指标CSV](paper_tables.csv)
- [中文结果摘要](实验报告_中文.md)
- [验证选择、源码与模型哈希](protocol.json)
- [重新生成的RGB推理示例](qualitative/figures.json)

复现入口：`python reproduce.py run current --workspace workspaces/paper`；只运行已备好模型后的融合阶段：`python reproduce.py run selected-fusion --workspace workspaces/paper`。推理默认读取本目录选定系数，也可用`--fusion-weight`显式指定。扫描及评价不重新训练模型。
