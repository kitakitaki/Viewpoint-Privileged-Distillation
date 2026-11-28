# Virtual KITTI 2 样例图

下列图片来自 [NAVER LABS Europe 的 Virtual KITTI 2 官方页面](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)及其官方 RGB、深度、实例分割数据包，仅用于研究讨论。`rgb_00000.jpg`、`depth_00000.png` 和 `instancegt_00000.png` 是 `Scene01/15-deg-left/Camera_0` 的同一原始帧；`rgb_00020.jpg` 是该序列之后的另一帧。其余缩略图来自官网，展示多个场景或条件的拼图，不能视作与上述原始帧逐像素对齐。

## 同帧 RGB、深度和车辆实例对照

此图由原始数据绘制，颜色仅用于表示深度数值：上排是整张图，下排放大右侧车辆。该车可见像素的深度范围为 3.53–7.63 米，中位数为 4.51 米；这不是车厢内部或被遮挡表面的深度。

![同帧对照](frame0_rgb_depth_instance_visualization.png)

## 原始 RGB 帧 0

![Scene01/15-deg-left/Camera_0/frame 0](rgb_00000.jpg)

## 原始 RGB 帧 20

![Scene01/15-deg-left/Camera_0/frame 20](rgb_00020.jpg)

## 帧 0 的车辆实例掩码

不同颜色代表不同车辆，黑色不是车辆。

![Frame 0 instance mask](instancegt_00000.png)

## 官网多场景缩略图

[RGB 拼图](rgb.jpg) · [深度拼图](depth.jpg) · [车辆框拼图](boxes.jpg) · [真实 KITTI、Virtual KITTI 1 与 Virtual KITTI 2 对比](compare.jpg)

官网说明：深度为 16 位灰度 PNG，像素值 1 对应 1 厘米；实例掩码像素值是 `trackID+1`，0 表示非车辆。官网缩略图中的深度灰度不适合直接用肉眼判断精确距离。

## 车辆观测角分布

下图由官方 `pose.txt` 与 `bbox.txt` 计算：左相机、每辆车可见面积至少 1000 像素。八个区间都有样本，但覆盖很不均衡；不同条件和连续帧高度相关，不能把 80,213 个观测当作独立的车辆身份。统计见 [`../../data/angle_distribution_visible.json`](../../data/angle_distribution_visible.json)。

![清晰车辆观测角分布](angle_distribution_visible.png)
