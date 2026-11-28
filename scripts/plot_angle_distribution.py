"""Plot visible-vehicle observation angle distribution from audited text labels."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

source = Path("data/angle_distribution_visible.json")
output = Path("references/vkitti2_examples/angle_distribution_visible.png")
data = json.loads(source.read_text(encoding="utf-8"))
edges = data["bin_edges_degrees"]
labels = [f"{left} to {right}" for left, right in zip(edges[:-1], edges[1:])]
clone = np.array(data["observation_counts"]["clone"], dtype=float)
all_conditions = np.array(data["observation_counts"]["all_conditions"], dtype=float)
clone_pct = clone / clone.sum() * 100
all_pct = all_conditions / all_conditions.sum() * 100
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
ax.bar(x - 0.18, clone_pct, width=0.36, label=f"clone, {int(clone.sum()):,} observations", color="#1f77b4")
ax.bar(x + 0.18, all_pct, width=0.36, label=f"all conditions, {int(all_conditions.sum()):,} correlated observations", color="#ff9b3d")
for i, value in enumerate(clone_pct):
    ax.text(i - 0.18, value + 0.7, f"{value:.1f}%", ha="center", fontsize=9)
ax.set_xticks(x, labels, rotation=35, ha="right")
ax.set_xlabel("Observation angle alpha (degrees, 45-degree bins)")
ax.set_ylabel("Share of visible vehicle observations (%)")
ax.set_title("Virtual KITTI 2: viewpoint coverage is highly imbalanced")
ax.set_ylim(0, max(clone_pct.max(), all_pct.max()) + 9)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
fig.text(0.5, -0.02, "Camera_0; visible mask area >= 1000 px. Frames and conditions are correlated, not independent car identities.", ha="center", fontsize=9)
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180, bbox_inches="tight")
print(output)
