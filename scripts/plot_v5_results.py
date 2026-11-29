"""Publication-scale plots from the frozen three-seed result files."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from angle_distill_v5 import RUN


def main():
    results = json.loads((RUN / "final_analysis.json").read_text())
    teachers = json.loads((RUN / "teacher_results.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    values = [
        [teachers[str(seed)][mode]["test"]["shape_mae_m"] for seed in (42, 7, 123)]
        for mode in ("B", "D")
    ]
    axes[0].bar(
        [0, 1],
        [np.mean(v) for v in values],
        yerr=[np.std(v, ddof=1) for v in values],
        capsize=4,
        color=["#5284a6", "#d67b33"],
    )
    axes[0].set_xticks([0, 1], ["$T_0$ control\n(zero-angle)", "$T_{\\alpha}$\n(angle-conditioned)"])
    axes[0].set_title("Teachers: left camera")
    for ax, split, title in zip(
        axes[1:], ("test", "right"), ("Students: left camera", "Students: right camera")
    ):
        stats = results["results"][split]["stats"]
        labels = ("baseline", "plain", "angle")
        ax.bar(
            range(3),
            [stats[label]["mean"] for label in labels],
            yerr=[stats[label]["std"] for label in labels],
            capsize=4,
            color=["#828282", "#5284a6", "#d67b33"],
        )
        ax.set_xticks(range(3), ["Direct", "Zero-angle control distill.", "Angle-teacher distill."])
        ax.set_title(title)
    for ax in axes:
        ax.set_ylabel("Vehicle shape MAE (m)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RUN / "final_comparison.png", dpi=300)
    fig.savefig(RUN / "final_comparison.pdf")
    plt.close(fig)
    with plt.rc_context({"font.size": 8}):
        fig, axes = plt.subplots(2, 1, figsize=(3.25, 4.2))
        axes[0].bar(
            [0, 1],
            [np.mean(v) for v in values],
            yerr=[np.std(v, ddof=1) for v in values],
            capsize=3,
            color=["#5284a6", "#d67b33"],
        )
        axes[0].set_xticks([0, 1], ["$T_0$\n(zero-angle)", "$T_{\\alpha}$\n(angle-conditioned)"])
        axes[0].set_title("Teacher conditioning: left camera")
        x = np.arange(3)
        for offset, split, color, label in [
            (-0.18, "test", "#5284a6", "Left camera"),
            (0.18, "right", "#d67b33", "Right camera"),
        ]:
            stats = results["results"][split]["stats"]
            keys = ("baseline", "plain", "angle")
            axes[1].bar(
                x + offset,
                [stats[k]["mean"] for k in keys],
                width=0.36,
                yerr=[stats[k]["std"] for k in keys],
                capsize=2,
                color=color,
                label=label,
            )
        axes[1].set_xticks(x, ["Direct", "$T_0$ control\ndistill.", "$T_{\\alpha}$ teacher\ndistill."])
        axes[1].set_title("Angle-free students")
        axes[1].legend(frameon=False, fontsize=7, loc="upper right")
        for ax in axes:
            ax.set_ylabel("Shape MAE (m)")
            ax.set_ylim(0, 0.44)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        fig.tight_layout()
        target = Path("manuscript/figures")
        target.mkdir(exist_ok=True)
        fig.savefig(target / "v5_teacher_student.png", dpi=350)


if __name__ == "__main__":
    main()
