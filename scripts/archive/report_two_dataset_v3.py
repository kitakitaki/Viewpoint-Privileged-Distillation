"""Render measured v3 results into the existing Chinese and English manuscript."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path("runs/two_dataset_v3")


def main():
    results = json.loads((RUN / "whole_frame_results.json").read_text())
    angle = json.loads((RUN / "results.json").read_text())["angle"]
    real = json.loads((RUN / "realcar_pretrain_results.json").read_text())
    flat = json.loads((RUN / "flat_shape_control.json").read_text())
    names = {
        "A": "基础深度 A",
        "B": "无角度修正 B",
        "C": "预测角度修正 C",
        "D": "匹配车辆真值角度 D",
        "C_gated": "预测角度＋权重",
        "C_scratch": "预测角度，不做真实数据预训练",
    }
    table = "| 方法 | 验证形状 MAE/m | 测试形状 MAE/m | 测试整图 AbsRel | 测试平均距离误差/m |\n|---|---:|---:|---:|---:|\n"
    for key, name in names.items():
        v, t = results["val"][key], results["test"][key]
        table += f"| {name} | {v['shape_mae_m']:.4f} | {t['shape_mae_m']:.4f} | {t['full_absrel']:.5f} | {t['mean_depth_mae_m']:.4f} |\n"
    zh = f"""# 3DRealCar＋Virtual KITTI 2 四阶段实验报告

日期：2026-11-21。以下为已经执行的单种子小规模实验，不是投稿最终结果。数据、训练和评估文件位于 `runs/two_dataset_v3`，未替换上一轮权重。

## 数据与深度核验

从作者 Google Drive 的 HQ200.zip 按 HTTP 字节范围提取 24 辆车、385 组 RGB／深度／置信度／相机参数；每车均匀选取约 16 个视角，第一辆车保留了先前额外下载的一帧。文件逐一通过 ZIP CRC 校验。包含轿车、SUV、MPV、货车、三轮车等，因此它是车辆混合子集，不能称为纯乘用车实验。

深度为 256×192 uint16 PNG，置信度取值为 0、1、2。按每帧相机内参与 ARKit 位姿，对高置信度像素做跨视图重投影：24 辆车的“像素值÷1000、Z 深度”假设的中位相对不一致为 0.00965；同尺度视线距离解释为 0.02850，÷500 的 Z 解释为 0.01788，÷2000 的 Z 解释为 0.04088。这支持毫米编码的前向深度解释，但不是作者提供的正式解码规范，也没有证明扫描器深度无噪声。核验包含静态背景像素，并受运动物体、遮挡、位姿误差及不同假设的可见像素变化影响，不能当作深度精度真值测试。

按置信度值 2 筛选后有 363 个预测车辆图块：训练 16 辆车／242 图块、验证 4 辆／64 图块、测试 4 辆／57 图块。同车图像不跨集合。3DRealCar 角度由旧版 ResNet18 角度头生成伪标签，未独立核验，不能称为真值角度或可靠新增角度标注。

Virtual KITTI 2 固定抽取 440 帧：Scene01/02/06 训练侧 240 帧、Scene18 验证 80 帧、Scene20 测试 120 帧。预测出 1796 个合格车辆图块（960／239／597）。新角度头及修正网络只用 Scene01/02，Scene06 的 153 个图块单独用于权重校准。冻结的旧基础深度网络曾使用 Scene06。原图测试覆盖全部 565 个合格真值车辆观测，包括预测分割漏掉的车辆；验证为 237 个。

## 阶段 1：先验生成，已完成

整图基础深度沿用已训练的 ResNet18 编码器＋轻量解码器，输入 640×192 RGB，输出米制深度。分割使用 torchvision COCO Mask R-CNN ResNet50-FPN，接收整图 RGB，输出类别、框和掩码；保留 car/bus/truck、分数≥0.5、原图面积≥1000 像素的候选。

两模型均冻结。每辆车裁成有 25% 边距的正方形 128×128 图块，缓存 RGB、基础深度、预测掩码和监督标签。掩码以图块分辨率处理并贴回原图；该降采样会引入轮廓误差。3DRealCar 每帧选取面积较大且靠近画面中央的车辆，已做 24 车代表帧掩码拼图检查；没有逐帧人工标注质检。

## 阶段 2：观测角及不确定性，已完成

沿用旧角度头的 ResNet18 参数，改成 RGB＋基础深度＋掩码五通道输入、36 个水平角度区间输出。以圆周软标签交叉熵训练 8 轮；只更新第一层、最后一个残差阶段及分类头。训练使用 747 个匹配的道路车辆图块及 242 个真实数据伪标签图块，后者损失权重为 0.2。按 Scene18 角度误差选权重。

概率分布给出圆周平均方向、熵、合向量长度及二维方向向量协方差。协方差来自网络输出分布，并未校准成真实角误差的协方差。验证／测试角度 MAE 为 {angle['val']:.2f}°／{angle['test']:.2f}°，仅计算与真值车辆 IoU≥0.5 的预测候选。此角度头仍不准确。

## 阶段 3：真实形状预训练＋道路米制微调，已完成

修正器是带跳连的三层 U 形网络。输入 RGB、基础深度标准化形状、掩码、基础深度均值／标准差和角度；输出车辆形状图及一个平均距离偏移量。没有额外的无角度推理分支，B 仅作为独立对照模型。

真实数据阶段训练 8 轮：标签在有效车辆区域减均值、除标准差，只监督标准化形状及相邻／间隔 4 像素深度差，不把它当成百分比修正。道路阶段训练 12 轮：在 807 个 Scene01/02 预测车辆图块上，以米制像素误差＋形状误差＋深度差误差微调；按 Scene18 形状 MAE 选权重。输出为 `D0 + ΔD`，ΔD 允许非零均值。幅度由每车 D0 均值、可学习形状增益及距离偏移头共同确定，不是所有车辆共用一个固定米制换算系数。

B 为固定零角度，C 为新角度头预测，D 为匹配车辆的真值角度诊断。预测掩码未匹配到真值车辆时，D 回退旧模型伪角度，因此不是所有预测候选都具有真值角度。3DRealCar 阶段 C/D 都使用旧模型伪角度。三版本各自以种子 42 开始训练；未做多种子统计。

在 3DRealCar 未见车辆测试图块上，无角度模型的标准化形状 MAE 为 {real['B']['test']['standardized_shape_mae']:.4f}、含伪角度模型为 {real['C']['test']['standardized_shape_mae']:.4f}，常数形状对照为 {real['B']['test']['flat_mae']:.4f}。模型学到少量可迁移形状信息，但这里也未显示伪角度的额外收益；只有四辆测试车辆，不能作强结论。

## 阶段 4：权重学习与整图合成，已完成

冻结 C，在 Scene06 校准一个 11→24→1 的 sigmoid 权重网络。输入为角度分布的熵、合向量长度、协方差三项，以及基础深度均值、相对起伏、掩码面积、修正绝对幅度、修正均值和检测分数。训练目标是由深度标签计算的截断最小二乘最佳权重，目标同时考虑绝对残差和中心化形状残差。训练 200 轮，没有使用验证／测试真值训练权重。

推理为 `D = D0 + w·ΔD`，w∈[0,1]；权重只乘车辆角度修正网络的输出。按照检测分数处理掩码重叠，最终只在重建后的预测车辆掩码内更新；掩码外与 D0 完全一致。推理不按真值有效深度筛选像素。独立 RGB 推理程序已经实际运行，输出 6 个车辆候选、类别／框／观测角／不确定性／权重和整图深度，不读取真值文件。

## 原图结果

{table}

常数车辆形状对照在验证／测试上的形状 MAE 为 {flat['val']['shape_mae_m']:.4f}／{flat['test']['shape_mae_m']:.4f} 米。它比较零形状与真值中心化形状，不需要把真值平均距离输入模型。当前 B/C/D 都未超过这个对照，因此不能把相对 A 的下降解释为已学好车头、车侧等内部细节。

本轮结果：①显式预测角度未优于无角度；②权重削弱了原本已在纠正噪声的残差，使形状误差反而增大；③加入真实数据预训练后 C 的测试形状误差比不预训练略低，但验证形状和整图 AbsRel 并未一致改善，不能证明稳定迁移收益；④允许平均深度变化可以降低车辆平均距离误差，但不保证整图绝对指标改善。

本轮使用预测掩码、更少训练帧、不同网络和不同距离修正目标，不能把数值与此前真值掩码 v2 直接比较。Scene20 已在此前研究中被查看，本轮仍是探索性实验，不是全新盲测。没有人为根据本轮测试结果调整权重。伪角度质量、预测掩码边界、混合车型和小样本都限制解释。当前结果不支持直接形成“角度有效”的正面论文结论。

## 可复查产物

- 训练：`scripts/train_two_dataset_v3.py`；日志 `training.log`、`ablation.log` 及各阶段 JSONL，权重 `angle.pt`、`*_pretrain.pt`、`*_metric.pt`、`gate.pt`。
- 原图指标：`whole_frame_results.json`，逐车指标 `*_vehicle_scores.json`；图块指标另见 `results.json`，两者不可混用。
- 数据与核验：`sample_selection.json`、`depth_audit.json`、`vkitti_frames.json`、`realcar_rois.json`、`vkitti_rois.json`。
- 纯 RGB 推理：`scripts/predict_two_dataset_v3.py`；输出 `rgb_only_demo/refined_depth_m.npy`、`vehicles.json`、`inference.png`。
- 后续应优先核验真实数据角度及预测掩码造成的形状误差，再扩大数据和角度覆盖。当前不应继续堆叠更复杂的加权网络来假定获得收益。
"""
    (RUN / "实验报告_中文.md").write_text(zh, encoding="utf-8")
    prefix = "\n\n## 2026-11-21：双数据集四阶段实验已执行\n\n"
    short = f"""已提取并核验 24 辆 3DRealCar，完成预测掩码先验、角度／不确定性、形状预训练与道路微调、权重网络及整图推理。真实数据角度为未经独立核验的伪标签。

{table}

测试常数形状对照为 {flat['test']['shape_mae_m']:.4f} 米，仍优于当前所有修正版本。角度及权重未显示额外收益，暂不能声称学好内部结构。完整数据划分、训练方法、原始日志及限制见 [本轮实验报告](../runs/two_dataset_v3/实验报告_中文.md)。本轮为探索性小规模实验。
"""
    for filename in ["manuscript/中文概述.md", "manuscript/paper_zh.md"]:
        path = Path(filename)
        old = path.read_text(encoding="utf-8")
        marker = "<!-- TWO_DATASET_V3 -->"
        old = old.split(marker)[0].rstrip()
        path.write_text(old + "\n\n" + marker + prefix + short, encoding="utf-8")
    report = Path("STAGE_REPORTS.md")
    old = (
        report.read_text(encoding="utf-8").split("<!-- TWO_DATASET_V3 -->")[0].rstrip()
    )
    report.write_text(
        old
        + "\n\n<!-- TWO_DATASET_V3 -->\n"
        + zh.replace("# 3DRealCar", "## 3DRealCar", 1).replace("(../runs/", "(runs/"),
        encoding="utf-8",
    )
    texrows = []
    english = {
        "A": "Prior A",
        "B": "No angle B",
        "C": "Predicted angle C",
        "D": "Matched true angle D",
        "C_gated": "C + learned gate",
        "C_scratch": "C, no real pretraining",
    }
    for key, label in english.items():
        x = results["test"][key]
        texrows.append(
            f"{label} & {x['shape_mae_m']:.3f} & {x['full_absrel']:.5f} \\\\"
        )
    tex = (
        r"""\section{Exploratory Two-Dataset Automatic Pipeline}
\label{sec:v3}
We additionally execute a small automatic pipeline with predicted masks.
It uses 24 vehicles and 385 RGB-D views from the official 3DRealCar HQ200
archive, separated by vehicle into 16/4/4 training/validation/test instances.
There are 242/64/57 usable predicted ROIs after confidence filtering.
The subset includes passenger cars, trucks, and three-wheel vehicles.
Scanner depth PNGs have 256 by 192 uint16 values. Testing camera-motion
reprojection on 24 scans supports interpreting values divided by 1000 as
camera-axis depth: the median across scans of median relative disagreement
is 0.00965, versus 0.02850 for ray distance at the same scale. This empirical
check is not an author-provided decoder or a depth-accuracy benchmark.
Pretraining uses centered, standard-deviation-normalized depth shapes.

We freeze the previous full-image depth model and COCO Mask R-CNN.
The latter predicts car/bus/truck masks with score at least 0.5 and area
at least 1000 original pixels. We select 240/80/120 Virtual KITTI frames
on the training/validation/test sides, obtaining 960/239/597 predicted ROIs.
Scene01/02 train the new heads; Scene06 calibrates the gate, Scene18 selects
checkpoints, and Scene20 supplies exploratory evaluation. The frozen prior
was previously trained with Scene06 as well. Masks are processed at ROI
resolution and reconstructed for whole-frame inference.

A ResNet18 angle head receives RGB, the predicted mask, and prior depth.
It predicts a distribution over 36 circular bins, trained for eight epochs
with circular soft-target cross entropy. Real-image angles are unverified
pseudo labels from the previous angle model, weighted by 0.2; they are
not ground truth. The distribution provides a circular mean, entropy,
resultant length, and direction-vector covariance; these are not calibrated
estimates of actual angular error. Validation/test angular MAE is
78.93/73.48 degrees on candidates matched at mask IoU 0.5.

A small U-shaped network receives RGB, normalized prior shape, mask,
prior mean and spread, and angle. It predicts shape and a mean offset,
using eight epochs of real-image shape pretraining and twelve epochs of
metric fine-tuning. The metric correction combines a learned shape gain
with the predicted prior mean and the offset head. Thus its mean need not
be zero. B, C and D use the same architecture and seed 42; D uses true
angles for matched candidates and pseudo-angle fallback for unmatched ones.
Real-image pretraining always uses pseudo angles when an angle is supplied.

After freezing C, a sigmoid MLP learns a scalar weight on 153 Scene06 ROIs.
Its inputs are predicted angular uncertainty, prior depth statistics,
mask area, correction magnitude and mean, and detection score. Targets are
clipped least-squares residual weights combining absolute and centered
depth errors. At inference,
\begin{equation}
D(p)=D_0(p)+\sum_i M_i(p)w_i\Delta D_i(p).
\end{equation}
No reference depth or angle enters C or its gate at inference. Overlaps
follow detection score, and pixels outside reconstructed predicted masks
remain exactly unchanged. An independent RGB-only inference script was
executed and produced depth and vehicle metadata without reading labels.

\begin{table}[t]
\centering
\caption{Exploratory automatic-mask pipeline: 120 test frames and 565 true
vehicle observations, including misses. Shape MAE is in metres.}
\label{tab:v3}
\begin{tabular}{lrr}
\hline
Method & Shape MAE & Full AbsRel \\
\hline
"""
        + "\n".join(texrows)
        + r"""
\hline
\end{tabular}
\end{table}

Table~\ref{tab:v3} shows no extra benefit from predicted angles or the
current gate. The flat-shape control scores 0.554 m, outperforming all
refiners in this experiment. Lower error than the noisy prior therefore
does not establish accurate internal shape. Without real-image
pretraining, C scores 1.147 m, versus 1.116 m with it, but validation shape
and full-image AbsRel do not consistently improve. This single-seed result
does not establish a robust transfer gain. Real-image held-out standardized
shape MAE is 0.707/0.712 for B/C, versus 0.767 for a flat shape.
The gate attenuates corrections toward a noisy prior and worsens shape.
Pseudo-angle quality, mask boundaries, mixed vehicle types and the small
sample all limit interpretation. The previously examined Scene20 is not
a fresh confirmatory test. These results are not directly comparable to
the earlier larger, true-mask experiment.
"""
    )
    Path("manuscript/two_dataset_v3_results.tex").write_text(tex, encoding="utf-8")
    paper = Path("manuscript/paper.tex")
    text = paper.read_text(encoding="utf-8")
    if "\\input{two_dataset_v3_results}" not in text:
        text = text.replace(
            "\\begin{thebibliography}",
            "\\input{two_dataset_v3_results}\n\n\\begin{thebibliography}",
            1,
        )
    start = text.index("3DRealCar contains dense multiview captures")
    end = text.index("\n\nWe compare four settings", start)
    text = (
        text[:start]
        + r"""3DRealCar contains dense multiview captures of individual real vehicles
~\cite{du20253drealcar}. Our initial true-mask study did not use it.
Section~\ref{sec:v3} reports the subsequently audited real-data subset,
relative-shape pretraining, and automatic-mask experiment. Its unverified
pseudo angles must not be interpreted as ground-truth orientation labels."""
        + text[end:]
    )
    text = text.replace(
        "the predicted masks have not yet been fed through the depth pipeline.",
        "the initial mask audit was separate from refinement. Section~\\ref{sec:v3}\nsubsequently evaluates predicted masks through the complete pipeline.",
    )
    paper.write_text(text, encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for mode in ["B", "C", "D"]:
        records = [
            json.loads(x)
            for x in (RUN / f"{mode}_metric.jsonl").read_text().splitlines()
        ]
        axes[0].plot(
            [x["epoch"] for x in records],
            [x["val_shape_mae"] for x in records],
            label=mode,
        )
    axes[0].set(xlabel="Fine-tuning epoch", ylabel="Validation ROI shape MAE (m)")
    axes[0].legend()
    keys = list(names)
    values = [results["test"][k]["shape_mae_m"] for k in keys]
    axes[1].bar(["A", "B", "C", "D", "C + gate", "C scratch"], values)
    axes[1].axhline(
        flat["test"]["shape_mae_m"],
        color="black",
        linestyle="--",
        label="Flat-shape control",
    )
    axes[1].set(ylabel="Test original-resolution shape MAE (m)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RUN / "results.png", dpi=160)
    print("Updated Chinese report, manuscript sections, and results figure.")


if __name__ == "__main__":
    main()
