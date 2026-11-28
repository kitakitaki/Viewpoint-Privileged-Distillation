"""Synchronize completed v12 evidence into the bilingual manuscript and reports."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("runs/reprojected_real_v12")
SOURCES = ("base", "none", "vkitti", "real")
NAMES = dict(base="原强学生", none="无辅助融合", vkitti="额外道路融合", real="真实重投影融合")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def section(path, block, chinese):
    phrase = "对齐模型的留出扫描车辆" if chinese else "The aligned model's held-out scanner"
    block = block.replace(phrase, "\\par\n\\begin{samepage}\n" + phrase)
    block = block.rstrip() + "\n\\par\\end{samepage}\n"
    content = path.read_text(encoding="utf-8")
    start, end = "% BEGIN V12 KITTI\n", "% END V12 KITTI\n"
    if start in content:
        a, b = content.index(start), content.index(end) + len(end)
        content = content[:a] + start + block + end + content[b:]
    else:
        marker = "\\begin{samepage}\n\\section{" + ("结论" if chinese else "Conclusion") + "}"
        content = content.replace(marker, start + block + end + "\n" + marker)
    path.write_text(content, encoding="utf-8")


def main():
    road = read(ROOT / "final_analysis.json")["results"]
    kitti = read(ROOT / "kitti_diagnostic/final_analysis.json")
    frames = read(ROOT / "full_resolution/frames_test.json")
    predicted = read(ROOT / "full_resolution/predicted_test.json")
    scanner = {source: float(np.mean([read(Path("runs/real_shape_evaluation/v12") / f"{source}_seed{seed}_test.json")["normalized_shape_mae"] for seed in (42, 7, 123)])) for source in SOURCES}
    for source in SOURCES[:-1]:
        assert kitti["comparisons"][source]["real_improved_seeds"] == 3
    gains = {source: 100 * kitti["comparisons"][source]["relative_shape_reduction"] for source in SOURCES[:-1]}
    interval = kitti["comparisons"]["none"]["image_cluster_interval_95_m"]
    en = r"\subsection{Measured Real-Road Transfer}" + "\n"
    zh = r"\subsection{真实道路实测点迁移}" + "\n"
    en += f"On the previously reported KITTI diagnostic, joint reprojection reduces three-seed measured-point shape MAE by {gains['none']:.2f}\\% against no auxiliary supervision, {gains['vkitti']:.2f}\\% against extra-road supervision, and {gains['base']:.2f}\\% against the original student. Every seed improves against all three controls. The image-cluster 95\\% interval for real minus no-auxiliary MAE is $[{interval[0]:.6f},{interval[1]:.6f}]$ m across 53 images. All weights and fusion coefficients are selected on Scene18; this KITTI subset is not used for training or checkpoint selection. Table~\\ref{{tab:kittiv12}} reports the fixed-point comparison.\n"
    zh += f"在此前已报告的KITTI诊断集上，联合重投影的三种子实测点形状MAE，相对无辅助监督下降{gains['none']:.2f}\\%，相对额外道路监督下降{gains['vkitti']:.2f}\\%，相对原学生下降{gains['base']:.2f}\\%。每个种子均优于三个对照。按53张图像聚类，真实组减去无辅助组MAE的95\\%区间为$[{interval[0]:.6f},{interval[1]:.6f}]$米。所有参数和融合系数在Scene18选择，该KITTI子集不参与训练或检查点选择。表\\ref{{tab:kittiv12}}给出固定实测点比较。\n"
    for chinese in (False, True):
        caption = "第十二轮KITTI车辆形状：三种子均值，形状MAE附样本标准差。119个车辆实例、53张图像、50250个激光点。" if chinese else "V12 KITTI car shape: three-seed means; shape MAE includes sample standard deviation. 119 car instances, 53 images, 50250 laser points."
        header = "方法 & 形状MAE/m & NMAE & 排序" if chinese else "Method & Shape MAE/m & NMAE & Order"
        lines = [r"\begin{table}[t]", r"\centering", "\\caption{" + caption + "}", r"\label{tab:kittiv12}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrr}", r"\hline", header + r" \\", r"\hline"]
        for source, label in zip(SOURCES, ("原模型", "无辅助", "额外道路", "真实") if chinese else ("Original", "No aux.", "Extra road", "Real")):
            m = kitti["results"][source]
            lines.append(f"{label} & ${m['mean_shape_mae_m']:.4f}\\pm{m['std_shape_mae_m']:.4f}$ & {m['normalized_shape_mae']:.4f} & {m['depth_order_accuracy']:.4f}" + r" \\")
        lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
        paragraph = "\n".join(lines)
        if chinese:
            zh += paragraph
        else:
            en += paragraph
    numbers = [frames[s]["shape_mae_m"] for s in ("real", "none", "vkitti")]
    pn = [predicted[s]["shape_mae_m"] for s in ("real", "none", "vkitti")]
    en += f"At original resolution, seed-42 shape MAE is {numbers[0]:.6f} m for real supervision, {numbers[1]:.6f} m for no auxiliary loss and {numbers[2]:.6f} m for extra-road supervision. With predicted masks, the corresponding values are {pn[0]:.6f}, {pn[1]:.6f} and {pn[2]:.6f} m. Full-image AbsRel does not improve. The aligned model's held-out scanner NMAE is {scanner['real']:.6f}, against {scanner['none']:.6f} and {scanner['vkitti']:.6f}; the earlier raw-real model retains the larger scanner-domain gain in Table~\\ref{{tab:realeval}}.\n"
    zh += f"原始分辨率下，种子42的形状MAE为真实监督{numbers[0]:.6f}米、无辅助损失{numbers[1]:.6f}米、额外道路监督{numbers[2]:.6f}米。预测掩码下，对应为{pn[0]:.6f}、{pn[1]:.6f}和{pn[2]:.6f}米，整图AbsRel未改善。对齐模型的留出扫描车辆NMAE为{scanner['real']:.6f}，对照为{scanner['none']:.6f}和{scanner['vkitti']:.6f}；此前原始真实监督模型在扫描域保留了表\\ref{{tab:realeval}}中更大的收益。\n"
    section(Path("manuscript/paper.tex"), en, False)
    section(Path("manuscript/chinese/paper_zh.tex"), zh, True)

    table = ["| 条件 | 原模型 | 无辅助 | 额外道路 | 真实重投影 |", "|---|---:|---:|---:|---:|"]
    for split, values in road.items():
        table.append("| " + split + " | " + " | ".join(f"{values['metrics'][s]['mean_shape_mae_m']:.6f}" for s in SOURCES) + " |")
    report = "# 第十二轮完整报告：真实车辆结构与道路相机适配\n\n状态：九组匹配训练、三种子、两个预留条件、整图、预测掩码和KITTI实测点评估完成。\n\n"
    report += f"真实道路KITTI的三种子平均形状MAE为0.343655米，相对无辅助融合改善{gains['none']:.2f}%，相对额外道路融合改善{gains['vkitti']:.2f}%，三个种子均改善。该结果对应119个车辆实例、53张图像、50250个稀疏实测激光点。它是此前已报告的诊断子集；全部v12参数按Scene18选择。\n\n"
    report += "## 全部道路条件\n\n" + "\n".join(table) + "\n\n30度相机与阴天是本轮预留条件；其余为已报告场景诊断。真实数据在所有条件下优于额外道路辅助，但五个道路图块测试条件的观测等权平均误差均未超过无辅助融合。它们来自同一Scene20，不代表新增地理场景。\n\n"
    report += "## 实测道路的配对结果\n\n"
    for source in SOURCES[:-1]:
        c = kitti["comparisons"][source]
        report += f"相对{NAMES[source]}：平均误差差值{c['real_minus_control_shape_mae_m']:.6f}米，按图像聚类的95%区间[{c['image_cluster_interval_95_m'][0]:.6f}, {c['image_cluster_interval_95_m'][1]:.6f}]米，{c['improved_images']}/53图像改善，3/3训练种子改善。\n\n"
    report += "## 训练数据与流程\n\n保留18辆真实训练车466个原始视角标签和顺序，全部16个角度区间各23—42张。真实扫描深度为相机光轴Z；按车长归一化抵消共同尺度。相机位姿推导观测角，车头符号逐车核对。六个邻近视角提供点与RGB，重新投影到水平道路相机。近似补全表面只承载外观，实测高置信点单独提供深度监督。训练道路深度处理遮挡，冻结主干重新预测合成RGB的D0。\n\n每批16主道路＋8辅助，15轮余弦衰减，主干学习率0.0003、辅助头0.0001、形状辅助0.1、视角余弦0.05。共享B初始化和D教师监督。固定0.75原学生＋0.25新分支。所有对照保持更新数与主道路顺序一致。\n\n"
    report += "![视角覆盖与相机俯角](training_domain_alignment.png)\n\n![数据重投影](render_examples.png)\n\n"
    report += f"## 整图与真实车辆\n\n种子42原分辨率形状MAE：真实{numbers[0]:.6f}，无辅助{numbers[1]:.6f}，额外道路{numbers[2]:.6f}米。预测掩码：真实{pn[0]:.6f}，无辅助{pn[1]:.6f}，额外道路{pn[2]:.6f}米。整图AbsRel未改善。最终模型的扫描域NMAE为{scanner['real']:.6f}，额外道路为{scanner['vkitti']:.6f}；旧v8原始真实模型在该域的0.592411仍更好。\n\n"
    report += "## 部署与证据\n\n部署为两个五通道形状网络，共2330562参数，只输入RGB、D0/80和实例掩码。角度头、相对形状头与渲染器退出推理。九个导出模型均通过CPU原七通道对照和重载检查，最大差为0。车辆掩码外保持D0。\n\n[三种子训练审计](confirmation_training_audit.json)、[道路汇总](final_analysis.json)、[KITTI配对结果](kitti_diagnostic/final_analysis.json)、[实测几何及缓存检查](implementation_checks.json)、[新条件缓存检查](fresh_condition_audit.json)、[推理记录](rgb_only_demo/inference.json)、[逐车中间产物](rgb_only_demo/vehicle_intermediates.png)。\n\n[复现说明](README_reproduce_中文.md)。背景、类别及角度分组分析保存在view_type_diagnostic.json，均为诊断，不替换观测等权主要指标。\n"
    (ROOT / "实验报告_中文.md").write_text(report, encoding="utf-8")

    overview = "# 论文中文概述\n\n研究工作已得到可重复的真实道路车辆形状收益，保留全部匹配对照与混合结果。\n\n"
    overview += f"当前交付模型在KITTI的119个车辆实例、53张图像、50250个激光点上，三种子形状MAE为0.343655米，优于无辅助0.346885米和额外道路0.346654米，分别改善{gains['none']:.2f}%和{gains['vkitti']:.2f}%；三个训练种子均改善。KITTI仅作诊断评估，参数仍按Scene18选择。\n\n虚拟道路的两个预留相机／天气条件中，真实重投影优于原学生和额外道路，但没有超过无辅助融合。原图真值掩码下种子42有所改善，预测掩码下未超过匹配对照，整图AbsRel未改善。\n\n"
    overview += "## 模型与训练\n\n整图主干为ResNet-18编码器和卷积解码器，实例类别与掩码由冻结Mask R-CNN给出。原无角度学生和新分支分别预测车辆深度起伏，按0.75／0.25融合；统一距离偏移模块处理整车距离。掩码外保留基础深度。\n\n3DRealCar使用18辆车466个训练视图，每个角度区间23—42张。用实测光轴深度、相机位姿和车长建立相对形状及角标签。将RGB和实测几何共同投影到道路相机视角，再重新预测D0，处理绕车扫描与行车图像的俯角差异。道路米制监督学习最终尺度。角度只参与教师与训练辅助头，推理不预测或输入角度。\n\n## 其他已验证结果\n\n原角度教师蒸馏把道路形状误差从0.3205降至0.3107米。旧v8原始真实监督在两辆未见扫描车辆60视图上，相对额外道路把归一化形状MAE从0.6638降到0.5924，三个种子及两辆车均改善。该扫描域收益与最终道路模型分开报告。真实预训练、坐标头、冻结视觉编码器残差和仅改深度标签的失败接法也保留在阶段报告中。\n\n"
    overview += "阅读：[中文全文](paper_zh.md)、[中文PDF](论文中文版.pdf)、[英文稿](paper.tex)、[完整阶段报告](../runs/reprojected_real_v12/实验报告_中文.md)、[复现入口](../runs/reprojected_real_v12/README_reproduce_中文.md)。\n"
    Path("manuscript/中文概述.md").write_text(overview, encoding="utf-8")


if __name__ == "__main__":
    main()
