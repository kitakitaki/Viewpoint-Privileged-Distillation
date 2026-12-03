# Virtual KITTI 2 数据核查记录

数据来源：[NAVER LABS Europe 官方页面](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)。
参考论文PDF、官网缩略图和原始RGB／深度／实例掩码样例不随当前代码分发，
可从官方来源获取。深度为16位PNG，像素值1对应1厘米；实例掩码为trackID+1，
0表示非车辆。官方数据许可为CC BY-NC-SA 3.0。

早期核查使用Scene01/15-deg-left/Camera_0的frame 0，近车可见像素的深度范围
为3.53–7.63米、中位数为4.51米。这个数值描述可见表面，未涉及车厢内部或遮挡面。
本机生成的示例图留在本地；绘图入口为scripts/visualize_vkitti_sample.py。

## 车辆观测角分布

保留由官方pose.txt与bbox.txt计算的角度分布图。左相机、车辆可见面积至少1000像素；
八个区间都有样本，但覆盖不均衡。不同条件和连续帧高度相关，观测数不等于独立车辆数。
统计记录：[angle_distribution_visible.json](../../data/angle_distribution_visible.json)。

![清晰车辆观测角分布](angle_distribution_visible.png)
