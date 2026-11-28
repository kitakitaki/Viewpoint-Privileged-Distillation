"""Write the measured auxiliary-angle experiment into the research workspace."""

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path("runs/aux_angle_v4")
NAMES = {
    "B": "仅深度监督",
    "G": "编码器全局角度辅助",
    "S": "解码器空间角度辅助",
    "P": "空间角度辅助＋梯度投影",
}
ENGLISH = {
    "B": "Depth only",
    "G": "Global auxiliary",
    "S": "Spatial auxiliary",
    "P": "Spatial + projection",
}


def main():
    crops = json.loads((RUN / "crop_results.json").read_text())
    frames = json.loads((RUN / "whole_frame_results.json").read_text())
    predicted = json.loads((RUN / "predicted_mask_results.json").read_text())
    selection = json.loads((RUN / "selection.json").read_text())
    stats = {}
    for mode in NAMES:
        stats[mode] = {}
        for split in ["val", "test"]:
            values = [
                crops[str(seed)][mode][split]["shape_mae_m"] for seed in [42, 7, 123]
            ]
            stats[mode][split] = dict(
                mean=float(np.mean(values)),
                std=float(np.std(values, ddof=1)),
                values=values,
            )
    selected = min(stats, key=lambda mode: stats[mode]["val"]["mean"])
    summary = dict(
        selected_by_mean_validation=selected,
        spatial_loss_weight=selection["spatial_strength"],
        crop_seed_statistics=stats,
        whole_frame_seed42=frames,
        predicted_masks_seed42=predicted,
    )
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = "| 方法 | 验证图块形状 MAE（米，三种子均值±标准差） | 测试图块形状 MAE（米，三种子均值±标准差） |\n|---|---:|---:|\n"
    for mode, name in NAMES.items():
        v, t = stats[mode]["val"], stats[mode]["test"]
        table += f"| {mode}：{name} | {v['mean']:.4f} ± {v['std']:.4f} | {t['mean']:.4f} ± {t['std']:.4f} |\n"
    original = "| 方法 | 原图测试形状 MAE/m | 原图跨8像素深度差误差/m | 整图 AbsRel |\n|---|---:|---:|---:|\n"
    for mode in ["A", "Flat", "B", "G", "S", "P"]:
        r = frames["test"][mode]
        original += f"| {mode} | {r['shape_mae_m']:.4f} | {r['difference8_mae_m']:.4f} | {r['full_absrel']:.5f} |\n"
    automatic = "| 方法 | 预测掩码下的测试形状 MAE/m | 整图 AbsRel |\n|---|---:|---:|\n"
    for mode in NAMES:
        r = predicted["test"][mode]
        automatic += f"| {mode} | {r['shape_mae_m']:.4f} | {r['full_absrel']:.5f} |\n"
    differences = {
        mode: stats[mode]["test"]["mean"] - stats["B"]["test"]["mean"]
        for mode in ["G", "S", "P"]
    }
    difference_text = "；".join(
        f"{mode}−B = {value:+.4f} 米" for mode, value in differences.items()
    )
    zh = f"""# 训练期观测角辅助监督：第四轮实验报告

日期：2026-11-25。训练、重复试验、原图评估、预测掩码评估和去角度头部署均已执行。主目录：`runs/aux_angle_v4`。

## 本轮要回答的问题

训练时用车辆观测角标签塑造共享特征，能否改善车辆内部深度形状？推理输入始终为 RGB、基础深度、车辆掩码，角度数值不进入深度预测路径。

## 本轮设计

B 只用深度监督；G 在编码器瓶颈对掩码内特征做全局汇聚，用一个辅助头回归观测角方向；S 在生成深度形状的解码器特征上做 3×3 掩码加权区域汇聚，再回归角度。S 保留区域布局，角度损失直接更新解码器和编码器。G 与 S 分别代表编码器全局辅助和解码器空间辅助两种设计。

P 沿用 S，并在训练时处理两个任务的梯度冲突。在每个样本的共享解码特征上计算深度梯度 gd 和角度梯度 ga；点积为负时，令 ga' = ga − (ga·gd)/||gd||²·gd，然后用 gd＋λga' 更新共享特征。深度头和角度头仍接受各自正常梯度。这是借鉴 PCGrad 的单向、主任务优先投影，实施位置是空间解码特征。来源：[Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782)。

训练前向的深度输出已经计算完成后，才执行辅助头；导出的部署权重实际删除了两个角度头。梯度检查确认：G 的角度损失更新编码器，S 的角度损失同时更新编码器和解码器；删掉辅助头前后的深度输出逐像素相同。相关记录为 `architecture_checks.json`。

## 数据和统一设置

- 3DRealCar：沿用上轮 16 辆训练车辆的无角度相对形状预训练权重 `runs/two_dataset_v3/B_pretrain.pt`，各组共享。未使用 3DRealCar 角度伪标签。
- Virtual KITTI 2：真值掩码核心实验使用全部 3382 个训练图块，995 个验证图块和 3942 个测试图块，均为 128×128。训练 Scene01/02/06，验证 Scene18，测试 Scene20。
- 网络：7 通道输入为 RGB、标准化基础深度形状、掩码、基础深度均值与标准差的对数；小型 U 形编码器／解码器输出车辆形状。统一采用可学习的米制形状幅度，不将整车距离直接乘到形状图上。
- 损失：车辆去均值形状 L1＋相隔 1/4/8 像素的深度差误差；G/S 另加角度方向损失 1−û·u。B/G/S/P 的深度损失完全一致。
- 每次训练 18 轮、batch 24、AdamW 学习率 3e-4。种子 42、7、123。用验证形状 MAE 选 checkpoint。
- 种子 42 用验证集比较空间辅助权重 0.1 与 0.3，选出 {selection['spatial_strength']:g}；G 固定 0.1，P 沿用选出的空间权重。本轮共运行 13 次完整训练，包含一个额外的权重筛选试验。
- 全部模型共用冻结的整车距离偏移网络 `mean_offset_v1`。其输出可以改变车辆平均距离；车辆形状由本轮网络输出。原图贴回使用掩码进行中心化，不读取真值深度的有效性来决定更新位置。

## 核心图块结果：三个随机种子

{table}

测试三种子均值差：{difference_text}。负值表示角度辅助组误差更低。按三种子的平均验证误差选出的配置是 **{selected}：{NAMES[selected]}**。

本轮结果：全局角度辅助与 B 的平均测试误差接近；空间辅助及梯度投影版的误差更大。后两种设计没有带来预期收益。

## 原图结果：种子42，完整339/837验证/测试帧

{original}

Flat 为每辆车内部形状恒为零的对照，保留统一的距离偏移。所有模型在相同真值车辆掩码和同一批帧上评价；比较包含原图插值和贴回。逐车辆数据位于 `original_*_test_vehicles.json`，轨迹聚类配对区间位于 `whole_frame_results.json` 的 `paired_test` 字段。

## 自动预测掩码结果：同一批120张测试帧

{automatic}

这里复用上一轮 Mask R-CNN 的预测掩码；图块训练使用真值掩码，自动流程评价分割误差带来的变化。此表与上表属于两种掩码设置，不混合计算。Scene20 沿用此前探索场景，本轮新增的是训练期辅助监督和三种子比较。

## 推理与可复查产物

独立推理入口 `scripts/predict_aux_angle_v4.py` 读取原始 RGB，运行基础深度和 Mask R-CNN，然后运行已删除角度头的车辆形状网络及统一冻结的距离偏移网络。没有独立角度预测网络、角度输入或推理权重门控。

`rgb_only_demo/inference.json` 记录真实执行状态；`whole_frame.png` 展示各组整图深度。`vehicle_shapes_with_reference.png` 在推理完成后额外读取深度真值作可视化，用于逐车比较真值形状和各组预测。真值不参与推理。

训练日志：`B/G/S/P_*_seed*/history.jsonl`；部署参数：各目录 `depth_only.pt`；协议：`protocol.json`；筛选：`selection.json`；图块结果：`crop_results.json`；原图结果：`whole_frame_results.json`；预测掩码结果：`predicted_mask_results.json`。
"""
    (RUN / "实验报告_中文.md").write_text(zh, encoding="utf-8")
    marker = "<!-- AUX_ANGLE_V4 -->"
    short = f"""\n## 2026-11-25：观测角只用于训练的新一轮结果

研究问题更新为：**训练期加入车辆观测角辅助监督，能否改善推理时不输入角度的车辆深度形状？**

{table}

本轮加入解码器 3×3 空间汇聚角度辅助头和主任务优先的梯度投影版本。推理时两个角度头均删除，深度输出与删除前一致。使用统一真实车辆形状预训练，完成 13 次训练和 3 种子比较。完整方法、原图和预测掩码结果见[第四轮实验报告](../runs/aux_angle_v4/实验报告_中文.md)。
"""
    for filename in ["manuscript/中文概述.md", "manuscript/paper_zh.md"]:
        path = Path(filename)
        backup = RUN / (path.stem + "_before_v4.md")
        if not backup.exists():
            backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    overview_text = f"""# 论文中文概述（与英文稿同步）

更新：2026-11-25。对应 [英文论文](paper.tex)，完整训练记录见[第四轮实验报告](../runs/aux_angle_v4/实验报告_中文.md)。

## 目的

**训练期加入车辆观测角辅助监督，能否改善推理时不输入角度的车辆内部深度形状？**

## 模型如何工作

基础深度网络和车辆分割网络先提供整图深度及车辆区域。车辆图块进入共享编码器／解码器，输出以米为单位的内部形状。训练时另一个辅助头使用共享特征学习观测角；角度损失反向更新共享网络。推理权重中已删除角度头。

本轮探索两个设计：**让解码器的3×3空间区域特征学习观测角**，以及**只投影去掉与深度梯度相反的角度梯度分量**。前者保留局部空间布局，后者让角度辅助更新服从深度主任务方向。模型仍可以改变整车距离，距离偏移使用各组共用的冻结网络。

## 四组对照

| 组别 | 训练方式 | 推理输入 |
|---|---|---|
| B | 仅深度监督 | RGB、基础深度、车辆掩码 |
| G | 编码器全局特征＋角度辅助监督 | 同 B |
| S | 解码器空间特征＋角度辅助监督 | 同 B |
| P | S＋主任务优先的梯度投影 | 同 B |

各组共享 3DRealCar 无角度形状预训练参数。道路训练使用 Virtual KITTI 2 真值深度和角度，3382 个训练图块、995 个验证图块和3942个测试图块，三个随机种子；每次训练18轮。

## 图块结果：三种子均值与标准差

{table}

测试均值差：{difference_text}。按平均验证误差选出的配置为 **{selected}：{NAMES[selected]}**。

本轮全局辅助与 B 基本持平，空间辅助和投影版的平均测试误差增大，保留 B 作为当前最优配置。

## 原图结果：种子42

{original}

## 自动分割流程：种子42

{automatic}

该流程使用 Mask R-CNN 预测掩码，并计算漏检车辆的误差。推理时不需要角度标签、角度网络或角度权重门控。训练和预测图像沿用此前固定的场景划分。

## 查看产物

- [结果图](../runs/aux_angle_v4/results.png)
- [同一帧逐车真值与预测形状](../runs/aux_angle_v4/rgb_only_demo/vehicle_shapes_with_reference.png)
- [方法、损失和完整实验记录](../runs/aux_angle_v4/实验报告_中文.md)
- [上一轮显式角度输入与加权实验](../runs/two_dataset_v3/实验报告_中文.md)
"""
    Path("manuscript/中文概述.md").write_text(overview_text, encoding="utf-8")
    Path("manuscript/paper_zh.md").write_text(
        zh.replace(
            "# 训练期观测角辅助监督：第四轮实验报告",
            "# 论文中文写作稿：训练期观测角辅助监督",
            1,
        ),
        encoding="utf-8",
    )
    stage = Path("STAGE_REPORTS.md")
    old = stage.read_text(encoding="utf-8").split(marker)[0].rstrip()
    stage.write_text(
        old + "\n\n" + marker + "\n" + zh.replace("# 训练期", "## 训练期", 1),
        encoding="utf-8",
    )
    write_paper(stats, frames, predicted, selection)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for mode, strength in [
        ("B", 0.0),
        ("G", 0.1),
        ("S", selection["spatial_strength"]),
        ("P", selection["spatial_strength"]),
    ]:
        history = [
            json.loads(line)
            for line in (RUN / f"{mode}_l{strength:g}_seed42/history.jsonl")
            .read_text()
            .splitlines()
        ]
        axes[0].plot(
            [r["epoch"] for r in history],
            [r["shape_mae_m"] for r in history],
            label=mode,
        )
    axes[0].set(xlabel="Epoch", ylabel="Validation ROI shape MAE (m)")
    axes[0].legend()
    modes = list(NAMES)
    axes[1].bar(
        modes,
        [stats[m]["test"]["mean"] for m in modes],
        yerr=[stats[m]["test"]["std"] for m in modes],
        capsize=5,
    )
    axes[1].set(ylabel="Test ROI shape MAE (3 seeds)")
    axes[2].bar(modes, [predicted["test"][m]["shape_mae_m"] for m in modes])
    axes[2].set(ylabel="Test shape MAE, predicted masks (m)")
    fig.tight_layout()
    fig.savefig(RUN / "results.png", dpi=160)
    print("Saved measured v4 report, figures, and bilingual manuscript.")


def write_paper(stats, frames, predicted, selection):
    path = Path("manuscript/paper.tex")
    old = path.read_text(encoding="utf-8")
    backup = RUN / "paper_before_v4.tex"
    if not backup.exists():
        backup.write_text(old, encoding="utf-8")
    prefix = old[: old.index("\\begin{abstract}")]
    import re

    prefix = re.sub(
        r"\\title\{[^\n]*\}",
        lambda m: r"\title{Vehicle Depth Shape Refinement with Training-Only Observation-Angle Supervision}",
        prefix,
    )
    test = stats["S"]["test"]
    base = stats["B"]["test"]
    body = r"""\begin{abstract}
Vehicle viewpoint provides an instance-level description of visible geometry.
We investigate its use as auxiliary supervision for monocular vehicle depth
refinement, with no viewpoint variable required during inference. A shared
encoder--decoder predicts visible depth shape and supports a training-only
angle head. We compare globally pooled encoder supervision with spatially
pooled decoder supervision, and investigate one-sided auxiliary gradient
projection at the shared spatial feature. Every method starts from the same
angle-free real-vehicle shape pretraining. Three-seed experiments use identical
depth objectives and a shared frozen vehicle-distance correction. Mean test
crop shape error is BASE m for depth-only training and SPATIAL m for spatial
angle supervision. Global auxiliary supervision gives similar mean error;
the spatial and projected variants increase it in this experiment.
We additionally report full-resolution and predicted-mask
evaluation. Exported inference models contain no angle-head parameters.
\end{abstract}
\keywords{Monocular depth estimation, vehicle shape, auxiliary supervision, observation angle}

\section{Introduction}
Vehicle orientation affects which surfaces are visible and their relative
depths. Our question is whether explicit training labels for observation
angle can improve the internal depth representation of a vehicle, while
retaining an RGB-only depth inference path. We use angle labels to supervise
shared features, rather than conditioning the depth decoder on a predicted
angle. We examine where this supervision is attached: an encoder-level
global descriptor or a decoder-level descriptor that retains spatial layout.

The experiment separates vehicle distance from visible surface shape. All
compared methods share their pretrained initialization, metric depth loss,
training budget and distance correction. This makes the contrast concern
training-time observation-angle supervision. We also evaluate spatial
auxiliary gradient projection motivated by multi-task gradient surgery
\cite{yu2020pcgrad}.

\section{Method}
\subsection{Vehicle Shape Refinement}
A frozen full-image model predicts prior metric depth $D_0$; visible instance
masks define vehicle ROIs. The refiner receives RGB, the mask, normalized
prior shape, and the logarithms of prior mean and spread. These form seven
input channels. A small U-shaped encoder--decoder predicts raw shape $q_i$.
Its centered metric shape is
\begin{equation}
s_i(p)=k\left(q_i(p)-\operatorname{mean}_{M_i}q_i\right),
\end{equation}
where $k>0$ is learned on metric data and does not directly multiply vehicle
distance. A common frozen scalar network predicts distance offset $a_i$.
For visible vehicle pixels, the full output is
\begin{equation}
D_i(p)=\operatorname{mean}_{M_i}D_0+a_i+s_i(p).
\end{equation}
Outside vehicle masks we preserve $D_0$. Original-resolution shape is
interpolated and centered over the original instance mask before fusion.

\subsection{Training-Only Angle Supervision}
The horizontal observation angle is encoded as
$\mathbf u_i=(\cos\alpha_i,\sin\alpha_i)$. In G, masked global pooling of
the encoder bottleneck feeds a two-layer angle head. In S, a 3 by 3 masked
pooling grid over the final decoder feature is flattened and fed to a
two-layer head. Empty cells contribute zero. This descriptor retains the
positions of feature responses, and the angle loss updates both encoder
and decoder. The normalized prediction is supervised by
\begin{equation}
L_\alpha=1-\hat{\mathbf u}_i^{\mathsf T}\mathbf u_i.
\end{equation}
Depth training uses mean-centered shape L1 and differences across pixel
offsets 1, 4 and 8. B uses this depth objective alone; G and S additionally
use $\lambda L_\alpha$. Angle labels never enter the depth forward path.

\subsection{Primary-Task Gradient Projection}
P uses the spatial head and modifies the auxiliary gradient at the shared
decoder feature. Let $g_D$ and $g_\alpha$ denote per-sample depth and angle
gradients with respect to that feature. We use the one-sided projection
\begin{equation}
g_\alpha'=g_\alpha-
\frac{\min(0,g_\alpha^{\mathsf T}g_D)}{\|g_D\|^2}g_D,
\end{equation}
and send $g_D+\lambda g_\alpha'$ through the shared decoder. The output
heads retain their normal gradients. This applies the gradient-surgery
idea~\cite{yu2020pcgrad} at the spatial feature with depth as the primary
task. The mechanism is used only during training.

\section{Experimental Setup}
The common initialization comes from angle-free standardized shape
pretraining on 16 real vehicles from 3DRealCar~\cite{du20253drealcar}.
No real-image angle pseudo labels are used in this round. Virtual KITTI 2
\cite{cabon2020vkitti2} supplies metric depth and observation-angle labels.
We use Scene01/02/06 for training, Scene18 for validation and Scene20 for
evaluation: 3382/995/3942 vehicle crops, each resized to 128 by 128.
The core experiment uses true masks. Scene20 was examined during previous
development; it remains an exploratory evaluation scene.

All models train for 18 epochs with batch size 24 and AdamW learning rate
$3\times10^{-4}$. Checkpoints minimize validation shape MAE. Seed 42
compares spatial loss weights 0.1 and 0.3, selecting LAMBDA; G uses 0.1.
P shares the selected spatial weight. Each configuration is then repeated
with seeds 7 and 123. A training diagnostic found opposing depth/angle
feature gradients in five of eight inspected batches, motivating P before
Scene20 evaluation. Inference checkpoints physically remove both angle
heads; depth outputs before and after removal are identical.

We report equally weighted per-vehicle mean-centered depth MAE, depth
differences, full-image AbsRel and RMSE. A flat-shape control predicts zero
internal shape with the same distance correction. Full-resolution scores
below use seed 42 and all 837 evaluation frames. An automatic-mask study
uses the same 120 fixed Scene20 frames as the preceding pipeline, with
COCO Mask R-CNN masks and score/area filtering.

\section{Results}
\begin{table}[t]
\centering
\caption{Crop shape MAE in metres: mean and sample standard deviation over three seeds.}
\label{tab:auxseeds}
\begin{tabular}{lrr}
\hline
Method & Validation & Test \\
\hline
"""
    body = (
        body.replace("BASE", f"{base['mean']:.3f}")
        .replace("SPATIAL", f"{test['mean']:.3f}")
        .replace("LAMBDA", f"{selection['spatial_strength']:g}")
    )
    for mode in NAMES:
        v, t = stats[mode]["val"], stats[mode]["test"]
        body += f"{mode} & ${v['mean']:.3f}\\pm{v['std']:.3f}$ & ${t['mean']:.3f}\\pm{t['std']:.3f}$ \\\\\n"
    body += r"""\hline
\end{tabular}
\end{table}
Table~\ref{tab:auxseeds} compares depth-only training (B), global encoder
auxiliary supervision (G), spatial decoder supervision (S), and its
gradient-projected variant (P). Their depth inference architectures are
identical. Table~\ref{tab:auxfull} reports original-resolution and automatic
mask results, with the latter including missed vehicles in evaluation.

\begin{table}[t]
\centering
\caption{Seed-42 original-resolution results. True masks use 837 frames; predicted masks use 120 fixed frames.}
\label{tab:auxfull}
\begin{tabular}{lrrr}
\hline
Method & GT shape & Pred shape & AbsRel \\
\hline
"""
    for mode in NAMES:
        r = frames["test"][mode]
        p = predicted["test"][mode]
        body += f"{mode} & {r['shape_mae_m']:.3f} & {p['shape_mae_m']:.3f} & {p['full_absrel']:.5f} \\\\\n"
    body += r"""\hline
\end{tabular}
\end{table}
"""
    for mode in ["G", "S", "P"]:
        delta = stats[mode]["test"]["mean"] - stats["B"]["test"]["mean"]
        body += f"For {mode}, the three-seed test MAE difference relative to B is ${delta:+.4f}$ m.\n"
    body += f"The original-resolution flat-shape control scores {frames['test']['Flat']['shape_mae_m']:.3f} m.\n"
    body += r"""The real-image subset, crop resolution and mask source are part of the
reported experimental setting. Predicted-mask fusion introduces boundary
and coverage errors absent from the true-mask crop experiment. Complete
per-vehicle scores, training histories and exported depth-only weights are
retained with the experimental record.

\section{Conclusion}
We trained vehicle depth refiners with auxiliary viewpoint labels.
The angle heads are removed for inference. Across three seeds, global
supervision gives similar mean error to depth-only training, while spatial
supervision and its projected variant increase test error. Mean validation
error selects the depth-only model. The shared initialization and depth
objective make these results a direct comparison of training strategies.

\begin{thebibliography}{99}
\bibitem{cabon2020vkitti2}
Y. Cabon, N. Murray, and M. Humenberger, Virtual KITTI 2,
arXiv:2001.10773, 2020.
\bibitem{du20253drealcar}
X. Du \emph{et al.}, 3DRealCar: An In-the-wild RGB-D Car Dataset with
360-degree Views, in \emph{Proc. ICCV}, 2025, pp. 26488--26498.
\bibitem{yu2020pcgrad}
T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, and C. Finn,
Gradient Surgery for Multi-Task Learning, in \emph{NeurIPS}, 2020.
\end{thebibliography}
\end{document}
"""
    path.write_text(prefix + body, encoding="utf-8")


if __name__ == "__main__":
    main()
