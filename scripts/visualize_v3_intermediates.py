"""Plot actual subnetwork outputs captured during one RGB-only forward pass."""

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def masked(array, mask):
    return np.ma.masked_where(mask < 0.5, array)


def symmetric_limit(arrays):
    values = np.concatenate([np.asarray(a).ravel() for a in arrays])
    return max(0.01, float(np.max(np.abs(values))))


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    out = Path(args.directory)
    metadata = json.loads((out / "vehicles.json").read_text(encoding="utf-8"))
    rgb = np.array(Image.open(metadata["image"]).convert("RGB"))
    prior = np.load(out / "prior_depth_m.npy")
    final = np.load(out / "refined_depth_m.npy")
    native = np.load(out / "depth_native_m.npy")
    vehicles = metadata["vehicles"]
    data = []
    for vehicle in vehicles:
        with np.load(out / vehicle["intermediate_file"]) as values:
            data.append({key: values[key].copy() for key in values.files})
    colours = plt.get_cmap("tab10")(np.arange(len(vehicles)))

    fig, axes = plt.subplots(3, 1, figsize=(13, 10))
    axes[0].imshow(rgb)
    axes[0].set_title("Input RGB: 1242 x 375")
    im = axes[1].imshow(native, cmap="magma", vmin=0, vmax=80)
    axes[1].set_title("DepthNet raw depth output: 640 x 192 (m)")
    axes[2].imshow(prior, cmap="magma", vmin=0, vmax=80)
    axes[2].set_title("Bilinear resize to the original image (m)")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[1:], label="Depth (m)", fraction=0.018, pad=0.01)
    save(fig, out / "01_depthnet.png")

    overlay = rgb.astype(float) / 255
    label_map = np.zeros(rgb.shape[:2], dtype=int)
    for index, d in reversed(list(enumerate(data))):
        m = d["mask_probability"] >= 0.5
        overlay[m] = 0.6 * overlay[m] + 0.4 * colours[index, :3]
        label_map[m] = index + 1
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].imshow(overlay)
    for index, vehicle in enumerate(vehicles):
        l, t, r, b = vehicle["box"]
        axes[0].add_patch(
            Rectangle(
                (l, t), r - l, b - t, fill=False, edgecolor=colours[index], linewidth=2
            )
        )
        axes[0].text(
            l,
            t - 7,
            f"#{index+1} {vehicle['class_name']} {vehicle['score']:.3f}",
            color="white",
            fontsize=9,
            bbox=dict(facecolor=colours[index], alpha=0.9, edgecolor="none", pad=2),
        )
    axes[0].set_title("Mask R-CNN: retained class, score, box and instance masks")
    axes[1].imshow(label_map, cmap="tab10", vmin=1, vmax=10, interpolation="nearest")
    axes[1].imshow(
        np.ma.masked_where(label_map != 0, np.ones_like(label_map)),
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Retained binary instance masks; white = background")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    save(fig, out / "02_maskrcnn.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for index, (ax, d, vehicle) in enumerate(zip(axes.flat, data, vehicles)):
        box = tuple(round(value) for value in vehicle["box"])
        probability = np.asarray(Image.fromarray(d["mask_probability"]).crop(box))
        im = ax.imshow(probability, cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"#{index+1} foreground probability")
        ax.axis("off")
    fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        fraction=0.02,
        pad=0.015,
        label="Mask probability before thresholding",
    )
    save(fig, out / "02_mask_probabilities.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
    for index, (ax, d, vehicle) in enumerate(zip(axes.flat, data, vehicles)):
        degrees = np.rad2deg(d["angle_centres_rad"])
        predicted = np.rad2deg(vehicle["alpha_rad"])
        entropy, resultant = d["uncertainty_features"][:2]
        ax.bar(degrees, d["angle_probabilities"], width=8, color=colours[index])
        ax.axvline(
            predicted,
            color="red",
            linewidth=1.5,
            label=f"Circular mean {predicted:.1f} deg",
        )
        ax.set_title(f"#{index+1}   H={entropy:.3f}, R={resultant:.3f}")
        ax.set(
            xlim=(-185, 185),
            xlabel="Observation angle (degrees)",
            ylabel="Predicted probability",
        )
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.legend(fontsize=8)
    fig.suptitle(
        "AngleNet output: 36-bin distributions (no true angle used)", fontsize=15
    )
    fig.tight_layout()
    save(fig, out / "03_anglenet.png")

    # One shared metre scale across vehicles allows comparisons without rescaling tricks.
    shape_limit = symmetric_limit([d["predicted_shape_m"] for d in data])
    correction_limit = symmetric_limit([d["correction_m"] for d in data])
    fig, axes = plt.subplots(len(data), 6, figsize=(16, 3 * len(data)))
    for index, d in enumerate(data):
        panels = [
            d["rgb"],
            masked(d["prior_depth_m"], d["mask"]),
            masked(d["predicted_shape_m"], d["mask"]),
            masked(d["correction_m"], d["mask"]),
            masked(d["weighted_correction_m"], d["mask"]),
            masked(d["gated_roi_depth_m"], d["mask"]),
        ]
        for col, (ax, panel) in enumerate(zip(axes[index], panels)):
            if col == 0:
                ax.imshow(panel)
            elif col in (1, 5):
                ax.imshow(panel, cmap="magma", vmin=0, vmax=80)
            else:
                lim = shape_limit if col == 2 else correction_limit
                ax.imshow(panel, cmap="coolwarm", vmin=-lim, vmax=lim)
            ax.axis("off")
            if col == 0:
                ax.set_title(f"#{index+1} RGB", fontsize=10)
            elif index == 0:
                ax.set_title(
                    [
                        "",
                        "Prior depth (m)",
                        "Predicted shape (m)",
                        "Raw correction (m)",
                        "Weighted correction (m)",
                        "Gated depth (m)",
                    ][col],
                    fontsize=10,
                )
    fig.suptitle(
        f"Same scales across vehicles: depth 0..80 m; shape +/-{shape_limit:.2f} m; correction +/-{correction_limit:.2f} m",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, out / "04_shapenet_all_vehicles.png")

    for index, (d, vehicle) in enumerate(zip(data, vehicles)):
        fig, axes = plt.subplots(3, 3, figsize=(12, 11))
        panels = [
            ("RGB crop (network input)", d["rgb"], None, None),
            ("Predicted mask (network input)", d["mask"], "gray", (0, 1)),
            (
                "Prior depth (m)",
                masked(d["prior_depth_m"], d["mask"]),
                "magma",
                (0, 80),
            ),
            ("Raw shape-head output (unitless)", d["raw_shape_head"], "coolwarm", None),
            (
                "Centred shape q (unitless)",
                masked(d["centred_shape"], d["mask"]),
                "coolwarm",
                None,
            ),
            (
                "Metric predicted shape A*k*q (m)",
                masked(d["predicted_shape_m"], d["mask"]),
                "coolwarm",
                (-shape_limit, shape_limit),
            ),
            (
                "Raw correction delta D (m)",
                masked(d["correction_m"], d["mask"]),
                "coolwarm",
                (-correction_limit, correction_limit),
            ),
            (
                "Weighted correction w*delta D (m)",
                masked(d["weighted_correction_m"], d["mask"]),
                "coolwarm",
                (-correction_limit, correction_limit),
            ),
            (
                "Gated ROI depth, before paste/clip (m)",
                masked(d["gated_roi_depth_m"], d["mask"]),
                "magma",
                (0, 80),
            ),
        ]
        for ax, (title, panel, cmap, limits) in zip(axes.flat, panels):
            if cmap == "coolwarm" and limits is None:
                lim = symmetric_limit([panel])
                limits = (-lim, lim)
            kwargs = {} if limits is None else dict(vmin=limits[0], vmax=limits[1])
            im = ax.imshow(panel, cmap=cmap, **kwargs)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
            if cmap is not None:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
        fig.suptitle(
            f"Vehicle #{index+1}: A={float(d['mean_depth_m']):.3f} m, k={float(d['shape_gain']):.5f}, b={float(d['offset_coefficient']):+.4f}\nMean offset A*b={float(d['mean_offset_m']):+.3f} m; angle={np.rad2deg(vehicle['alpha_rad']):.1f} deg; gate w={vehicle['weight']:.3f}",
            fontsize=13,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(fig, out / f"vehicle_{index+1:02d}_detail.png")

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 8), gridspec_kw=dict(height_ratios=[1, 2])
    )
    axes[0].bar(
        np.arange(1, len(data) + 1), [v["weight"] for v in vehicles], color=colours
    )
    axes[0].set(
        ylim=(0, 1),
        xlabel="Vehicle ID",
        ylabel="Gate weight w",
        title="Gate output: one scalar per vehicle",
    )
    feature_names = [
        "Entropy H",
        "Resultant R",
        "Cov xx",
        "Cov yy",
        "Cov xy",
        "log(mean D0)/5",
        "std(D0)/mean(D0)",
        "Mask area fraction",
        "mean(abs(delta))/mean(D0)",
        "mean(delta)/mean(D0)",
        "Detection score",
    ]
    values = np.stack([d["gate_input"] for d in data], axis=1)
    axes[1].axis("off")
    table = axes[1].table(
        cellText=[[f"{v:.4f}" for v in row] for row in values],
        rowLabels=feature_names,
        colLabels=[f"#{i+1}" for i in range(len(data))],
        cellLoc="center",
        loc="center",
        colWidths=[0.105] * len(data),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    fig.tight_layout()
    save(fig, out / "05_gate.png")

    fig, axes = plt.subplots(3, 1, figsize=(14, 11))
    axes[0].imshow(prior, vmin=0, vmax=80, cmap="magma")
    axes[0].set_title("Prior depth D0 (m)")
    axes[1].imshow(final, vmin=0, vmax=80, cmap="magma")
    axes[1].set_title("Final depth after resizing, masking and clipping (m)")
    lim = symmetric_limit([final - prior])
    im = axes[2].imshow(final - prior, vmin=-lim, vmax=lim, cmap="coolwarm")
    axes[2].set_title("Actual final change: final - prior (m); grey = unchanged")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.018, pad=0.01, label="Depth change (m)")
    save(fig, out / "06_composition.png")

    # Verify captures reproduce the same correction formula without a second model.
    checks = []
    for index, d in enumerate(data):
        reconstructed = (
            d["predicted_shape_m"] + d["mean_offset_m"] - d["prior_centred_shape_m"]
        ) * d["mask"]
        error = float(np.max(np.abs(reconstructed - d["correction_m"])))
        assert np.isclose(d["angle_probabilities"].sum(), 1, atol=1e-6)
        assert error < 1e-4
        checks.append(
            dict(vehicle_id=index + 1, correction_reconstruction_max_error_m=error)
        )
    old = out.parent / "refined_depth_m.npy"
    comparison = float(np.max(np.abs(final - np.load(old)))) if old.exists() else None
    (out / "capture_checks.json").write_text(
        json.dumps(
            dict(
                vehicles=checks,
                previous_demo_max_abs_difference_m=comparison,
                gt_used=metadata["gt_used"],
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    sections = [
        (
            "1. 基础深度网络 DepthNet",
            "01_depthnet.png",
            "这是网络预测的深度，不是真值。原始输出 640×192，再插值到原图。",
        ),
        (
            "2. 检测分割网络 Mask R-CNN",
            "02_maskrcnn.png",
            "编号贯穿后续全部图。展示通过阈值的六辆车；所有未筛选候选的原始框、分数、类别及掩码概率均另存为 NPZ。",
        ),
        (
            "2a. 分割网络的前景概率输出",
            "02_mask_probabilities.png",
            "各车检测框内的原始前景概率，范围 0–1；达到 0.5 才进入二值掩码。",
        ),
        (
            "3. 观测角网络 AngleNet",
            "03_anglenet.png",
            "柱高为 36 个区间的预测概率，红线为圆周平均预测角。H 是归一化熵，R 是合向量长度；这里没有角度真值，也不能把分布当作已校准的可信概率。",
        ),
        (
            "4. 深度修正网络 ShapeNet",
            "04_shapenet_all_vehicles.png",
            "从左到右为 RGB、先验深度、预测的新相对形状、未加权修正、加权修正、图块最终深度。红色为正、蓝色为负；形状和修正使用各自跨车辆统一的色标，深度统一为 0–80 米。",
        ),
        (
            "5. 权重网络 Gate",
            "05_gate.png",
            "柱状图是每车权重，表格是实际输入的 11 个特征。修正量乘权重后才贴回。",
        ),
        (
            "6. 整图合成（数值处理）",
            "06_composition.png",
            "双线性放大修正、最近邻放大掩码，在车辆区域加回，裁剪到 0.1–80 米；重叠区域按检测分数优先。差值图展示修改量，不代表精度改善。",
        ),
    ]
    body = "".join(
        f"<section><h2>{title}</h2><p>{description}</p><a href='{filename}' target='_blank'><img src='{filename}' alt='{html.escape(title)}'></a></section>"
        for title, filename, description in sections
    )
    rows = []
    for i, (d, v) in enumerate(zip(data, vehicles)):
        rows.append(
            f"<tr><td>#{i+1}</td><td>{v['score']:.4f}</td><td>{np.rad2deg(v['alpha_rad']):+.2f}°</td><td>{v['weight']:.4f}</td><td>{float(d['mean_offset_m']):+.3f} m</td><td><a href='vehicle_{i+1:02d}_detail.png'>九宫格详情</a> · <a href='vehicle_{i+1:02d}.npz'>原始数组</a></td></tr>"
        )
    details = "".join(
        f"<details><summary>车辆 #{i+1}：原始形状头、中心化形状、距离偏移、修正及加权结果</summary><img src='vehicle_{i+1:02d}_detail.png' loading='lazy'></details>"
        for i in range(len(data))
    )
    document = f"""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>推理中间产物</title><style>body{{font-family:'Microsoft YaHei',sans-serif;max-width:1400px;margin:32px auto;padding:0 24px;background:#f4f6f8;color:#17212b}}h1{{font-size:28px}}section,details{{background:white;padding:22px;margin:22px 0;border-radius:10px}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{border:1px solid #ddd;padding:12px;text-align:left}}summary{{cursor:pointer;font-weight:bold}}p{{line-height:1.8}}a{{color:#155ba8}}</style><h1>同一帧的五个子网络输出</h1><p>输入：Virtual KITTI 2 Scene20 第 0 帧；此处所有产物来自实际模型前向计算，没有使用真值。图中文字采用英文，说明为中文。编号按检测分数排序，不代表距离排序。点击图片可以查看原尺寸。</p><table><tr><th>车辆</th><th>检测分数</th><th>预测水平观测角</th><th>修正权重</th><th>未加权平均距离偏移</th><th>查看</th></tr>{''.join(rows)}</table>{body}<h2>逐车展开全部细节</h2>{details}<p><a href='maskrcnn_raw_outputs.npz'>Mask R-CNN 全部原始候选</a> · <a href='vehicles.json'>车辆元数据</a> · <a href='capture_checks.json'>一致性校验</a></p></html>"""
    (out / "index.html").write_text(document, encoding="utf-8")
    print(
        json.dumps(
            dict(
                directory=str(out),
                vehicles=len(data),
                previous_demo_max_difference_m=comparison,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
