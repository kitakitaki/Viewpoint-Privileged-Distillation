"""Keep the supplied MATLAB Chinese plots and export matching English panels."""

import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT/"results/fusion_weight_curves"
    csv_path = ROOT/"runs/fusion_grid_v19/grid.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    figures = []
    for prior, stem, original, name in (
        ("weak", "resnet", "fusion_weight_resnet.png", "ResNet-18"),
        ("da", "da", "fusion_weight_DA.png", "Depth Anything V2 Base")):
        supplied = source/original
        destination = ROOT/f"manuscript/chinese/figures/fusion_weight_{stem}_zh.png"
        shutil.copyfile(supplied, destination)
        values = sorted((r for r in rows if r["prior"]==prior), key=lambda r:float(r["weight_real"]))
        x = np.array([float(r["weight_real"]) for r in values])
        y = np.array([float(r["mean_shape_mae_m"]) for r in values])
        best = int(y.argmin())
        width, height = Image.open(supplied).size
        plt.rcParams.update({"font.family":"Times New Roman", "font.size":9,
            "pdf.fonttype":42, "svg.fonttype":"none", "axes.unicode_minus":False})
        fig = plt.figure(figsize=(88/25.4,88*height/width/25.4),facecolor="white")
        ax = fig.add_axes([.19,.19,.77,.69])
        ax.plot(x,y,color="#2F6B91",linewidth=1.5)
        span=float(y.max()-y.min()); lo=float(y.min()-.15*span)
        ax.set(xlim=(0,1),ylim=(lo,float(y.max()+.15*span)),
            xlabel="Real-adapted student weight η",ylabel="Validation shape MAE (m)")
        ax.set_xticks(np.arange(0,1.01,.2))
        ax.plot([x[best],x[best]],[lo,y[best]],"--",color="#B8473D",linewidth=.9)
        ax.plot(x[best],y[best],"d",color="#B8473D",markeredgecolor="white",markersize=7)
        ax.text(x[best]+.12,y[best]+.80*span,
            f"η = {x[best]:.2f}\nMAE = {y[best]:.6f} m",color="#B8473D",fontsize=9,va="bottom")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(direction="out",labelsize=9)
        ax.grid(axis="y",linestyle="--",alpha=.15)
        ax.set_title(name,fontsize=9,fontweight="bold")
        target = ROOT/f"manuscript/figures/fusion_weight_{stem}_en.png"
        fig.savefig(target,dpi=450,bbox_inches=None)
        plt.close(fig)
        figures.append(dict(prior=prior,source=supplied.relative_to(ROOT).as_posix(),
            source_sha256=hashlib.sha256(supplied.read_bytes()).hexdigest(),
            chinese=destination.relative_to(ROOT).as_posix(),english=target.relative_to(ROOT).as_posix(),
            minimum_weight=float(x[best]),minimum_mae_m=float(y[best])))
    metadata=dict(source_data=csv_path.relative_to(ROOT).as_posix(),
        source_data_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),figures=figures,
        chinese_source="user-supplied MATLAB PNG, copied without pixel changes",
        english_source="same 101-point CSV, English labels; no SD band or legend")
    (ROOT/"manuscript/figures/fusion_weight_sources.json").write_text(
        json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
