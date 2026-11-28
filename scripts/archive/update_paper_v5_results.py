"""Synchronize the completed v5 result into the working bilingual manuscript."""

import json
import re
from pathlib import Path

ROOT = Path("runs/angle_distill_v5")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    result = read("final_analysis.json")
    stats = {split: value["stats"] for split, value in result["results"].items()}
    labels = {
        "baseline": "Direct supervision",
        "plain": "B distillation",
        "angle": "D distillation",
    }
    rows = []
    for label in labels:
        values = [
            f"${stats[s][label]['mean']:.3f}\\pm{stats[s][label]['std']:.3f}$"
            for s in ("val", "test", "right")
        ]
        rows.append(labels[label] + " & " + " & ".join(values) + r" \\")
    table = "\n".join(rows)
    abstract = r"""Vehicle observation angle describes the visible geometry of an instance.
We study its use as training-only privileged information for vehicle depth shape.
A teacher receives RGB, coarse depth, an instance mask and true observation angle;
the student receives no angle. We transport teacher shape and spatial feature
affinities into the coordinates of a reflected student crop. Matched students
share visual initialization, augmentation and optimization. Three-seed teacher
replication reduces mean evaluation shape MAE from 0.367 m to 0.261 m. The selected
student reduces MAE from 0.3205 m to 0.3107 m, compared with 0.3157 m for
no-angle-teacher distillation. An additional camera view gives a 3.11\% reduction
over direct supervision. We report per-track paired analysis, original-resolution
fusion and predicted-mask evaluation. The gain concerns vehicle shape; full-image
absolute relative depth error is slightly higher in the seed-42 angle student.
All deployed depth paths have five input channels and require no angle network.
"""
    results = r"""\section{Results}
\begin{table}[t]
\centering
\caption{Teacher shape MAE in metres. B has no angle input; D receives true angle.}
\label{tab:teachers}
\begin{tabular}{lrrrr}
\hline
Seed & Val B & Val D & Eval B & Eval D \\
\hline
42 & 0.260 & 0.186 & 0.382 & 0.254 \\
7 & 0.252 & 0.184 & 0.365 & 0.282 \\
123 & 0.239 & 0.186 & 0.353 & 0.246 \\
Mean & 0.250 & 0.185 & 0.367 & 0.261 \\
\hline
\end{tabular}
\end{table}
Teacher D improves in all three seeds (Table~\ref{tab:teachers}), reducing mean
evaluation MAE by 28.9\%. Holding seed-42 teacher weights and validation images
fixed gives 0.186 m with correct angles, 0.272 m with zero angle maps,
0.310 m with opposite angles, and 0.304 m with shuffled angles.

\begin{table}[t]
\centering
\caption{Selected students: mean and sample standard deviation over three seeds.
Left and right camera columns report evaluation shape MAE in metres.}
\label{tab:students}
\begin{tabular}{lrrr}
\hline
Method & Validation & Left & Right \\
\hline
@STUDENT_ROWS@
\hline
\end{tabular}
\end{table}
Table~\ref{tab:students} compares direct supervision and the two matched
distillation teachers. D distillation reduces mean left-camera MAE by 3.05\%
relative to direct supervision and by 1.58\% relative to B distillation.
The right-camera reductions are 3.11\% and 1.50\%, respectively. Two of the
three evaluation seeds improve over direct supervision in each camera.

For the left camera, the seed-averaged paired difference D minus direct
supervision is $-0.00976$ m, with a track-cluster 95\% interval of
$[-0.01331,-0.00563]$ m; 85 of 123 tracks improve. D minus B distillation is
$-0.00498$ m, with interval $[-0.00909,-0.00037]$ m; 71 of 123 tracks improve.
Right-camera intervals are $[-0.01401,-0.00610]$ m against direct supervision
and $[-0.00829,-0.00077]$ m against B distillation. These intervals resample
vehicle tracks and average per-observation errors over the three seeds.

\begin{table}[t]
\centering
\caption{Seed-42 original-resolution shape MAE/m and full-image AbsRel.
True masks use 837 frames; predicted masks use 120 fixed frames.}
\label{tab:full}
\begin{tabular}{lrrrr}
\hline
Method & GT shape & Pred shape & GT AbsRel & Pred AbsRel \\
\hline
Direct & 0.342 & 0.927 & 0.27481 & 0.27861 \\
B distill & 0.328 & 0.916 & 0.27481 & 0.27860 \\
D distill & 0.320 & 0.915 & 0.27493 & 0.27873 \\
\hline
\end{tabular}
\end{table}
Table~\ref{tab:full} shows that shape improvement persists after original-image
fusion. The predicted-mask D improvement over direct supervision is 1.35\%;
its improvement over B distillation is 0.16\%. Shared distance offsets keep
vehicle mean-depth correction common. Full-image AbsRel increases slightly
for D despite lower centered shape error. The flat-shape control scores
0.554 m with true masks.

\subsection{Validation-Driven Refinements}
Cold-start direct supervision gives 0.2475 m validation MAE. Output
distillation gives 0.2445 m for B and 0.2438 m for D; D spatial-difference
transfer gives 0.2400 m. Teacher initialization without reflection gives
0.2512 m for direct supervision, 0.2471 m for B distillation and 0.2262 m for D.
With reflection, cold-start direct/B/D scores are 0.2010/0.1876/0.1753 m.
Continued direct supervision with reflection reaches 0.1628 m, motivating a
shared B visual initialization for all final students.

An online teacher on reflected images gives 0.2104/0.1733 m for B/D feature
distillation. On 64 fixed training crops, teacher D error rises from 0.1264 m
on original images to 0.2956 m on reflected images. Transporting original-view
teacher predictions avoids this deterioration. At geometric weight 0.1,
shared-initialization output/relation transfer gives 0.1626/0.1617 m for B/D.
Transported affinity transfer gives 0.1654/0.1610 m and is selected before
confirmation seeds and two-camera evaluation.

\section{Conclusion}
Observation-angle conditioning provides a reproducible teacher advantage.
Transported geometric and spatial-affinity supervision transfers a small part
of this advantage to an angle-free student: approximately 3\% lower mean
evaluation shape error and 1.5\% lower error than matched no-angle distillation.
The measured gains fall below the predeclared 5\% and 2\% operational targets.
The effect becomes smaller with predicted masks, while full-image AbsRel is
slightly higher. The experiment identifies strong visual initialization and
view augmentation as important controls for assessing the extra value of
viewpoint privilege.
""".replace("@STUDENT_ROWS@", table)
    path = Path("manuscript/paper.tex")
    tex = path.read_text(encoding="utf-8")
    tex = re.sub(
        r"\\begin\{abstract\}.*?\\end\{abstract\}",
        lambda _: "\\begin{abstract}\n" + abstract + "\\end{abstract}",
        tex,
        flags=re.S,
    )
    start = tex.index(r"\section{Results")
    end = tex.index(r"\begin{thebibliography}")
    tex = tex[:start] + results + "\n" + tex[end:]
    tex = tex.replace(
        "Student confirmation\nand the reserved-camera evaluation are in progress.", ""
    )
    tex = tex.replace("The operational target", "The predeclared operational target")
    path.write_text(tex, encoding="utf-8")

    lines = [
        "# 第五轮完成：角度特权教师与无角度学生",
        "",
        "更新：2026-11-25。完成6个教师、27个学生，共33次训练。第六轮继续检验更强的结构信息转移。",
        "",
        "## 结果",
        "",
        "真值角度教师平均测试误差0.3666→0.2606米，下降28.9%。教师优势在三个种子均出现。",
        "",
        "学生最终方案为原图教师＋反射坐标下的深度和空间亲和关系蒸馏。三组都从同一B视觉参数初始化，继续训练15轮，增强、真值损失、学生结构相同。",
        "",
        "| 学生 | 验证/m | 左相机测试/m | 右相机确认/m |",
        "|---|---:|---:|---:|",
    ]
    chinese = {
        "baseline": "直接深度监督",
        "plain": "无角度教师蒸馏",
        "angle": "角度教师蒸馏",
    }
    for label in labels:
        values = [
            f"{stats[s][label]['mean']:.6f} ± {stats[s][label]['std']:.6f}"
            for s in ("val", "test", "right")
        ]
        lines.append("| " + chinese[label] + " | " + " | ".join(values) + " |")
    lines += [
        "",
        "左相机平均收益：相对直接监督3.05%，相对无角度教师蒸馏1.58%；右相机对应3.11%和1.50%。两个相机均有2/3种子改善。左相机D−直接监督的轨迹聚类95%区间为[−0.01331,−0.00563]米，D−无角度教师蒸馏为[−0.00909,−0.00037]米。",
        "",
        "预设5%／2%门槛尚未达到，本条路线已有小幅正收益，继续优化其结构监督。",
        "",
        "## 模型如何训练与推理",
        "",
        "教师D输入RGB、D0/80、车辆掩码、cosα、sinα。教师B的角度输入为零。学生从B的视觉参数初始化，输入RGB、D0/80、车辆掩码，训练时角度通道一直为零。",
        "",
        "教师看原图，学生以50%概率水平翻转图像、基础深度、掩码和真值形状。教师输出的深度和8×8／16×16特征位置同步翻转，几何蒸馏权重0.1，空间亲和关系权重0.5。亲和关系是两个位置的特征向量归一化内积，比较车辆区域内的空间结构，无需逐通道匹配。",
        "",
        "整车距离由共享冻结偏移网络处理，内部形状由学生输出。插值到原图后再次去均值，再与整车距离相加。掩码外保持基础深度。部署网络已删除两张无效角度输入及对应参数，只接收5通道；不运行角度预测网络。",
        "",
        "## 原图与自动掩码：种子42",
        "",
        "| 学生 | 真值掩码形状/m | 自动掩码形状/m | 真值掩码整图AbsRel | 自动掩码整图AbsRel |",
        "|---|---:|---:|---:|---:|",
        "| 直接监督 | 0.342164 | 0.927458 | 0.274807 | 0.278614 |",
        "| 无角度教师蒸馏 | 0.328259 | 0.916447 | 0.274806 | 0.278599 |",
        "| 角度教师蒸馏 | 0.320186 | 0.914967 | 0.274930 | 0.278726 |",
        "",
        "原图真值掩码评估837帧；自动掩码评估固定120帧、565个车辆观测，包含漏检车辆。自动掩码形状收益相对直接监督1.35%，相对无角度教师蒸馏0.16%。形状误差下降，整图AbsRel略增。",
        "",
        "## 数据与选模",
        "",
        "Virtual KITTI 2，训练Scene01/02/06共3382图块，验证Scene18共995图块，左相机测试Scene20共3942图块，右相机共3953个有效图块。核心训练用真值掩码；道路深度单位为米，形状指标对车辆深度分别去均值。",
        "",
        "所有配方与checkpoint按Scene18验证分数选取。配方先在种子42确定，再重复7和123，冻结后计算两相机结果。右相机与左相机属于同一场景的新视角。当前第五轮未使用3DRealCar初始化。",
        "",
        "完整探索与诊断见[实验报告](../runs/angle_distill_v5/实验报告_中文.md)。英文对应稿见[paper.tex](paper.tex)。",
    ]
    Path("manuscript/paper_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    overview = """# 论文中文概述（与英文稿同步）

更新：2026-11-25。第五轮完成33次训练；第六轮继续迭代。

**目前获得了小幅正收益。** 真值角度教师的三种子平均测试形状误差从0.3666降到0.2606米，下降28.9%。教师能力转移给不输入角度的学生后，左相机从0.3205降到0.3107米，下降3.05%；右相机下降3.11%。相对无角度教师蒸馏的额外收益约1.5%。

最终学生只输入车辆RGB、基础深度和掩码。角度只给训练时的教师，教师的形状和空间位置关系指导学生。学生推理时没有角度变量，也没有角度预测网络。

两种相机各有2/3种子改善；按车辆轨迹配对的误差区间指向改善。尚未达到预先设定的5%／2%收益门槛，因此继续优化结构蒸馏，并留出另一个尚未查看的新相机朝向作下一轮确认。

自动掩码下的形状收益缩小：相对直接监督1.35%，相对无角度教师蒸馏0.16%；整图AbsRel略增。后续同时关注局部形状和完整流程的效果。

完整中文稿见[paper_zh.md](paper_zh.md)，英文稿见[paper.tex](paper.tex)，详细结果见[第五轮实验报告](../runs/angle_distill_v5/实验报告_中文.md)。
"""
    Path("manuscript/中文概述.md").write_text(overview, encoding="utf-8")


if __name__ == "__main__":
    main()
