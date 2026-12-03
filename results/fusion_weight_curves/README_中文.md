# MAE与融合权重曲线

## 当前论文图

当前中文论文使用用户更新的[RN.png](RN.png)与[DA.png](DA.png)，横轴为“融合权重 η”，不含标准差带或图例。英文对应横轴为“Fusion weight η”。两图在第4.2节按ResNet-18、DA的顺序上下排列。

在项目根目录运行 `python scripts/prepare_fusion_paper_figures.py`，将这两张中文原图原样复制到论文，并从同一101点CSV生成英文图。输入路径与哈希见 `manuscript/figures/fusion_weight_sources.json`。

## 历史Python绘图版本

ResNet-18在η=0.37处取得最低平均验证形状MAE，数值为0.162755米；Depth Anything V2 Base在η=0.44处最低，为0.156694米。

![ResNet-18融合权重扫描](fusion_weight_resnet18.png)

![Depth Anything V2 Base融合权重扫描](fusion_weight_depth_anything_v2.png)

横轴η为真实数据适配学生S_R的权重，融合形状为(1−η)s₀＋ηs_R。纵轴为Scene18验证集995个车辆图块的形状MAE：先按车辆等权平均，再对种子42、7、123求均值。蓝线为三次训练均值，浅蓝带为±1个样本标准差，红色菱形为网格最低点，灰色空心点及虚线为原权重0.25。

两张图各使用完整的101个候选点，间隔0.01，直线连接原始点，不做平滑拟合。两张图分别设置纵轴范围，轴底部的双斜线标记非零起点；标准差带完整保留。

## 文件与复现

- 每条基线分别提供PNG、SVG和PDF。PNG为450 dpi预览，SVG保留可编辑文字，PDF为嵌入字体的矢量图。
- 每张图为88×80毫米，绘制尺寸等于放置尺寸，缩放比为1。全部可见文字均为9 pt，英文及数字使用Times New Roman，中文使用宋体（SimSun）；模型名称加粗。
- 图例另存于legend目录，可在论文排版时独立使用。
- 数据源为[runs/fusion_grid_v19/grid.csv](../../runs/fusion_grid_v19/grid.csv)。数据、脚本哈希和图形参数见figure_metadata.json。

在项目根目录运行：

    python scripts/plot_fusion_grid.py

绘图使用third_party/figure_style中的MIT许可样式模块，原始来源为nature-figure-production skill的nature_style.py。

## 绘图核查

- 数据为202行、8列；两条基线各101个权重，均保留三个种子结果。未删除或筛选任何候选。
- 采用折线图表达有序权重与MAE之间的关系；101根柱状图不利于比较曲线形状，平滑拟合会引入未测量的极值，均未采用。
- 主线、标准差带、原权重参照和网格最低点均直接由已发布CSV生成；红色标记配合菱形和虚线，避免仅依靠颜色传达最低点。
- 实际字体检查为9 pt，无越界文字；PNG及PDF渲染均已目视核查，PDF中文文字可提取，字体全部嵌入，无Type 3字体。
- 按用户既定要求采用Times New Roman和宋体，覆盖通用科研样式的Arial默认值。
- 无未解决的图形质量问题；精确最低点和物理尺寸均已核对。
