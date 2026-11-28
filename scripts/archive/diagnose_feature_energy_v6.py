"""Measure shared instance feature energy before choosing centered affinities."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from train_feature_distill_v5 import capture
from angle_distill_v5 import GeometryData, load_teacher


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    root = Path("runs/angle_distill_v6")
    root.mkdir(parents=True, exist_ok=True)
    data = GeometryData("train")
    indices = np.random.default_rng(42).choice(len(data), 64, replace=False)
    results = {}
    for mode in ("B", "D"):
        model, _ = load_teacher(mode, 42)
        features = capture(model)
        ratios = {name: [] for name in ("middle", "d3")}
        for start in range(0, len(indices), 8):
            ids = indices[start : start + 8]
            x = torch.stack([data[int(i)][0] for i in ids]).cuda()
            if mode == "D":
                a = torch.tensor(
                    [float(data.rows[int(i)]["alpha_rad"]) for i in ids], device="cuda"
                )
                x[:, 5] = a.cos()[:, None, None]
                x[:, 6] = a.sin()[:, None, None]
            model(x, x[:, 4])
            for name, value in features.items():
                mask = F.interpolate(x[:, 4:5], size=value.shape[-2:], mode="area")
                mean = (value * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)
                total = (value.square() * mask).sum((2, 3)) / mask.sum(
                    (2, 3)
                ).clamp_min(1)
                ratio = mean.square().sum(1) / total.sum(1).clamp_min(1e-8)
                ratios[name].extend(ratio.tolist())
        results[mode] = {
            name: float(np.mean(values)) for name, values in ratios.items()
        }
    (root / "feature_energy.json").write_text(
        json.dumps(
            dict(samples=64, split="train", shared_energy_fraction=results), indent=2
        ),
        encoding="utf-8",
    )
    print(results)


if __name__ == "__main__":
    main()
