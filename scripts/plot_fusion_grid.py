"""Plot each prior's complete validation-MAE fusion curve from the released CSV."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/figure_style"))
from nature_style import panel, apply_style, landed_report, set_outdir, export_legend

COLORS = dict(mean="#2F6B91", minimum="#B8473D", reference="#777777")


def draw(rows, prior, name, output):
    values = sorted((row for row in rows if row["prior"] == prior),
                    key=lambda row: float(row["weight_real"]))
    x = np.array([float(row["weight_real"]) for row in values])
    y = np.array([float(row["mean_shape_mae_m"]) for row in values])
    sd = np.array([float(row["sample_sd_m"]) for row in values])
    assert len(x) == 101 and np.allclose(x, np.arange(101)/100)
    best = int(np.argmin(y))

    spec = panel(placed_mm=88, height_mm=80, body_pt=9)
    apply_style(spec, tick=9, label=9, serif=True)
    plt.rcParams.update({"font.family": ["Times New Roman", "SimSun"],
        "mathtext.fontset": "stix", "savefig.bbox": None,
        "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=spec.figsize)
    ax = fig.add_axes([.19, .22, .77, .60])
    ax.fill_between(x, y-sd, y+sd, color=COLORS["mean"], alpha=.13, linewidth=0)
    ax.plot(x, y, color=COLORS["mean"], linewidth=1.5)

    low, high = float(np.min(y-sd)), float(np.max(y+sd))
    pad = (high-low)*.12
    low = np.floor((low-pad)/.0025)*.0025
    high = np.ceil((high+pad)/.0025)*.0025
    ax.set(xlim=(0, 1), ylim=(low, high),
        xlabel="真实适配学生权重 η", ylabel="验证集形状MAE (m)")
    ax.set_xticks(np.arange(0, 1.01, .2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#BFC6CC", linewidth=.4, linestyle="--", alpha=.3)
    ax.set_axisbelow(True)

    # References and annotations are computed from the same published grid.
    ax.axvline(.25, color=COLORS["reference"], linewidth=.7, linestyle=(0, (2, 3)))
    ax.plot(.25, y[25], marker="o", markersize=4.5, markerfacecolor="white",
            markeredgecolor=COLORS["reference"], markeredgewidth=.8)
    ax.text(.25, .97, "原权重\n0.25", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=COLORS["reference"], fontsize=9)
    ax.vlines(x[best], low, y[best], color=COLORS["minimum"], linewidth=.8,
              linestyle=(0, (3, 2)))
    ax.plot(x[best], y[best], marker="D", markersize=6,
            markerfacecolor=COLORS["minimum"], markeredgecolor="white", markeredgewidth=.5)
    ax.text(x[best]+.15, y[best]+.32*(high-low),
        f"η = {x[best]:.2f}\nMAE = {y[best]:.6f}",
        ha="left", va="center", color=COLORS["minimum"], fontsize=9)

    # Show that the y axis starts above zero; no tested weights are omitted.
    for bottom in (.015, .037):
        ax.plot([-.012, .012], [bottom-.008, bottom+.008],
            transform=ax.transAxes, color="white", linewidth=2, clip_on=False)
        ax.plot([-.012, .012], [bottom-.008, bottom+.008],
            transform=ax.transAxes, color="#333333", linewidth=.65, clip_on=False)

    handles = [Line2D([], [], color=COLORS["mean"], linewidth=1.5, label="三次训练均值"),
               Patch(facecolor=COLORS["mean"], alpha=.13, edgecolor="none", label="±1标准差")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.015, 1.035),
        ncol=2, frameon=False, borderaxespad=0, handlelength=1.3,
        columnspacing=.8, handletextpad=.4, fontsize=9)
    fig.text(.19, .965, name, fontsize=9, fontweight="bold", va="top")
    fig.text(.19, .04, "Scene18 · 995个车辆图块 · n=3", fontsize=9)
    fig.canvas.draw()
    sizes, violations = landed_report(fig, spec)
    assert violations == 0
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            assert box.x0 >= -.5 and box.y0 >= -.5 and box.x1 <= canvas.width+.5 and box.y1 <= canvas.height+.5, text.get_text()
    stem = "resnet18" if prior == "weak" else "depth_anything_v2"
    files = []
    for extension in ("png", "svg", "pdf"):
        file = output / f"fusion_weight_{stem}.{extension}"
        fig.savefig(file, dpi=450, facecolor="white", bbox_inches=None)
        files.append(file.name)
    if prior == "weak":
        set_outdir(output/"legend")
        export_legend(handles, "fusion_legend", ncol=2,
                      figsize=(88/25.4, 10/25.4), fontsize=9)
    plt.close(fig)
    return dict(prior=prior, model=name, curve="three-seed mean; straight segments between all 101 tested weights",
        band="plus/minus one sample standard deviation across three seeds",
        minimum_weight=float(x[best]), minimum_mae_m=float(y[best]),
        minimum_sample_sd_m=float(sd[best]), old_weight=.25, old_mae_m=float(y[25]),
        dimensions_mm=[88, 80], draw_scale=1, font_sizes=sizes,
        font_choice="Times New Roman and SimSun, 9 pt, following the user's manuscript preference",
        y_limits=[float(low),float(high)], colors=COLORS, output_files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"runs/fusion_grid_v19/grid.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"results/fusion_weight_curves")
    args = parser.parse_args()
    with args.source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    args.output.mkdir(parents=True, exist_ok=True)
    figures = [draw(rows, prior, name, args.output) for prior,name in
        (("weak", "ResNet-18"), ("da", "Depth Anything V2 Base"))]
    for file in args.output.rglob("*.svg"):
        text = "\n".join(line.rstrip() for line in file.read_text(encoding="utf-8").splitlines())+"\n"
        file.write_text(text, encoding="utf-8", newline="\n")
    metadata = dict(source=args.source.relative_to(ROOT).as_posix(),
        source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        figures=figures, independent_y_scales=True,
        axis_break="double slash marks the nonzero y-axis origin")
    (args.output/"figure_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
