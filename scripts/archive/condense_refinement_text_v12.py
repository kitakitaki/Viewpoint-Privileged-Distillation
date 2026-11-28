"""Remove duplicate narrative so the final bibliography does not spill alone."""

from pathlib import Path

EN = r"""\subsection{Validation-Driven Refinements}
Seed-42 cold-start D output distillation gives 0.2438 m validation MAE;
spatial-difference transfer gives 0.2400 m. With shared B initialization and
reflection, geometry and relation transfer gives 0.1617 m, while transported
affinity transfer gives the selected 0.1610 m. On 64 fixed training crops,
teacher D error rises from 0.1264 m on original images to 0.2956 m on reflected
images. Transporting original-view teacher predictions preserves the better
reference. Centering features before affinity construction gives 0.1646 m at
weight 0.1 and 0.1627 m at weight 0.3, against 0.1672 m for matched B at weight
0.3. These variants retain the selected recipe. The road-only study contains
six teachers and thirty students, or 36 training runs; full histories are archived.

"""
ZH = r"""\subsection{验证集驱动的方案改进}
种子42从随机参数开始的D输出蒸馏得到0.2438米验证MAE，空间深度差迁移为0.2400米。共享B初始化并反射增强后，几何与关系迁移为0.1617米，坐标映射后的亲和关系迁移为选定的0.1610米。在64个固定训练图块上，D教师误差从原图的0.1264米升至反射图的0.2956米，映射原图教师预测保留了更好的参考。先居中特征再构造亲和关系，权重0.1为0.1646米，权重0.3为0.1627米；权重0.3的匹配B对照为0.1672米。因此保留选定方案。纯道路研究包含6个教师和30个学生，总计36次训练，完整历史均已归档。

"""


def update(path, marker, replacement):
    text = path.read_text(encoding="utf-8")
    start = text.index(marker)
    end = text.index(r"\begin{figure}[t]", start)
    text = text[:start] + replacement + text[end:]
    text = text.replace("The comparison also includes\ntransfer of depth differences across spatially separated pixels.", "")
    text = text.replace("对照实验还包括对空间上相隔一定距离的像素之间的深度差进行迁移。", "")
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    update(Path("manuscript/paper.tex"), r"\subsection{Validation-Driven Refinements}", EN)
    update(Path("manuscript/chinese/paper_zh.tex"), r"\subsection{验证集驱动的方案改进}", ZH)
