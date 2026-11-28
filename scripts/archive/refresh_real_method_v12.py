"""Keep the bilingual method focused on the selected real-shape pipeline."""

from pathlib import Path

ENGLISH = r"""\subsection{Real-Shape Transfer Protocol}
We use the measured camera-axis depth and calibrated poses of
3DRealCar~\cite{du2025realcar}. Confidence-2 scanner pixels inside a frozen
predicted vehicle mask supervise shape. Multi-view back-projection aligns the
same vehicle's points in a common frame. We estimate a robust long-axis extent
$L_c$, remove ground-adjacent points, and define the auxiliary target
\begin{equation}
r_j=\frac{4.5}{L_c}C_{V_j}(Z_j).
\end{equation}
A common unknown scale in scanner depth and reconstructed length cancels.
Reference length 4.5 fixes a numerical unit; road supervision retains metres.
A separate training-only relative-shape head shares the depth decoder, so the
two targets need not have the same output scale.

We check the forward sign once per vehicle axis using RGB. Camera poses map
this axis to the camera-frame forward vector $h$ and its center to $t$.
The derived observation angle follows the road convention:
\begin{equation}
\alpha=\operatorname{wrap}\left[
\operatorname{atan2}(-h_z,h_x)-\operatorname{atan2}(t_x,t_z)\right].
\end{equation}
These are geometric labels. Front and rear views are approximately positive
and negative 90 degrees. A two-output head pools masked bottleneck features
and predicts a unit vector supervised by $(\cos\alpha,\sin\alpha)$ with cosine
loss. The selected branch starts from the same B visual weights as its controls
and retains D-teacher geometry and affinity supervision on road crops.

\subsection{Joint RGB-D Reprojection}
Elevated scanner captures and road cameras view different depth components.
In the expanded training set, scanner optical elevation has median 14.87
degrees, compared with 0.04 degrees for road observations. We therefore
reproject appearance and geometry together to a horizontal road camera.
Let $\boldsymbol\xi$ be centered left/up/forward coordinates normalized by
$4.5/L_c$. A constant axis conversion $A$ maps them to front/down/left.
For a training road placement with reference length $L_r$, render
\begin{equation}
\begin{aligned}
P'&=R_y(\alpha+\beta)\frac{L_r}{4.5}A\boldsymbol\xi+t',\\
\beta&=\operatorname{atan2}(t'_x,t'_z).
\end{aligned}
\end{equation}
Here $t'$ aligns the reconstructed floor to the road placement; $R_y$ changes
horizontal orientation. Projection with the road intrinsics preserves the
original $\alpha$ while changing camera elevation. Six neighboring captured
views supply RGB points. Filled geometry carries appearance in scanner holes;
only measured points supply depth targets. Separate nearest-depth rasterization
retains measured supervision. Training-scene depth determines foreground
occlusion. Old-car pixels are filled from nearby background, and the frozen
RGB depth network recomputes $D_0$ on the composite scene.

The expanded auxiliary set retains 18 cars and all 466 source view labels in
their original order, with 23--42 examples in each of sixteen angular bins.
All controls share the primary road order, reflection draws and update count.
Each batch contains 16 primary road and 8 auxiliary crops. Training uses
15 epochs with cosine decay, base learning rate 0.0003 and head learning rate
0.0001. Relative-shape geometry loss has weight 0.1; view-head cosine loss has
weight 0.05 separately on primary and auxiliary batches. The matched auxiliary
control uses extra road shapes, normalized by their labeled vehicle length.
It applies the same horizontal-depth transformation to the auxiliary labels.
The no-auxiliary arm retains the primary road and view objectives.

The new branch $s_R$ and frozen earlier student $s_0$ are combined by
\begin{equation}
s_{\mathrm{fused}}=0.75s_0+0.25s_R.
\end{equation}
Both outputs are centered in the instance mask. The same coefficient applies
to all auxiliary controls and is fixed before confirmation seeds 7 and 123.
Deployment physically removes both training heads and unused input channels.
It evaluates two five-input shape networks using RGB, prior depth and mask;
camera pose, angle labels and the renderer are used during training only.

"""

CHINESE = r"""\subsection{真实车辆形状迁移方案}
使用3DRealCar的实测相机光轴深度与标定相机位姿\cite{du2025realcar}，冻结预测车辆掩码内置信度为2的扫描像素提供形状监督。多视图反投影把同一辆车的点对齐到公共坐标系，估计稳健长轴范围$L_c$，去掉接近地面的点，并定义辅助目标
\begin{equation}
r_j=\frac{4.5}{L_c}C_{V_j}(Z_j).
\end{equation}
扫描深度与重建车长中的共同未知尺度相消。参考长度4.5固定数值单位，道路监督保留米制单位。训练专用的相对形状头与深度解码器共享特征，两个目标无需具有相同输出尺度。

利用RGB对每辆车的长轴前向符号核对一次。相机位姿将该轴映射为相机坐标系车头方向$h$，中心映射为$t$。推导观测角沿用道路约定：
\begin{equation}
\alpha=\operatorname{wrap}\left[
\operatorname{atan2}(-h_z,h_x)-\operatorname{atan2}(t_x,t_z)\right].
\end{equation}
这些是几何标签，正面与背面约为正负90度。二维输出头对掩码内瓶颈特征池化，预测单位向量，以$(\cos\alpha,\sin\alpha)$和余弦损失监督。选定分支与对照从相同B视觉参数开始训练，在道路图块上保留D教师几何与亲和关系监督。

\subsection{RGB与深度联合重投影}
高俯角扫描与道路相机观察的深度分量不同。扩大后的训练集中，扫描光轴俯角中位数14.87度，道路观测为0.04度。因此，将外观与几何共同重新投影到水平道路相机。令$\boldsymbol\xi$为以$4.5/L_c$归一化、居中的左／上／前车身坐标，固定轴变换$A$将其转换为前／下／左。对于参考车长为$L_r$的训练道路放置位置，渲染
\begin{equation}
\begin{aligned}
P'&=R_y(\alpha+\beta)\frac{L_r}{4.5}A\boldsymbol\xi+t',\\
\beta&=\operatorname{atan2}(t'_x,t'_z).
\end{aligned}
\end{equation}
其中$t'$将重建地面与道路放置位置对齐，$R_y$改变水平朝向。利用道路内参投影，在改变相机俯角的同时保留原$\alpha$。六个邻近采集视图提供RGB点；补全几何只在扫描孔洞中承载外观，仅实测点提供深度目标。单独的近深度光栅化保留实测监督。训练场景深度确定前景遮挡，原车像素由附近背景填补，再由冻结RGB深度网络在合成整图上重新计算$D_0$。

扩大后的辅助集保留18辆车和全部466个原始视角标签及其顺序，十六个角度区间各有23--42个样本。所有对照共享主道路顺序、反射随机数和更新次数。每批16个主道路与8个辅助图块，训练15轮、余弦衰减，主干学习率0.0003，辅助头学习率0.0001。相对形状几何损失权重0.1，视角头余弦损失在主批量和辅助批量上分别使用权重0.05。匹配辅助对照采用额外道路形状，按标注车长归一化，并对辅助标签进行同样的水平深度变换。无辅助组保留主道路与主视角目标。

新分支$s_R$与此前冻结的学生$s_0$按下式融合：
\begin{equation}
s_{\mathrm{fused}}=0.75s_0+0.25s_R.
\end{equation}
两个输出均在实例掩码内去均值。全部辅助对照使用相同系数，该系数在复核种子7和123之前固定。部署物理删除两个训练辅助头和未使用输入通道，计算两个五通道形状网络，只使用RGB、基础深度与掩码；相机位姿、角标签和渲染器仅在训练阶段使用。

"""


def update(path, start_marker, end_marker, replacement):
    text = path.read_text(encoding="utf-8")
    start, end = text.index(start_marker), text.index(end_marker)
    path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")


if __name__ == "__main__":
    update(Path("manuscript/paper.tex"), r"\subsection{Real-Shape Transfer Protocol}", r"\section{Experimental Setup}", ENGLISH)
    update(Path("manuscript/chinese/paper_zh.tex"), r"\subsection{真实车辆形状迁移方案}", r"\section{实验设置}", CHINESE)
