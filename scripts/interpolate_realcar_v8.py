"""Matched validation-only weight and output interpolation with real training."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from angle_distill_v5 import GeometryData, StudentNet, student_evaluate
from train_two_dataset_v3 import centre, per_mean

RUN = Path("runs/realcar_shape_v8/interpolation_seed42")
GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]


def state(path):
    return torch.load(path, map_location="cpu", weights_only=False)["model"]


@torch.no_grad()
def predictions(model, data, path):
    cached = np.lib.format.open_memmap(
        path, mode="w+", dtype="float32", shape=(len(data), 128, 128)
    )
    for x, _, valid, indices in DataLoader(data, batch_size=16):
        cached[indices.numpy()] = (
            centre(model.shape_forward(x.cuda()), valid.cuda()).cpu().numpy()
        )
    cached.flush()
    return cached


@torch.no_grad()
def output_scores(base, extra, data):
    values = {a: [] for a in GRID}
    for _, target, valid, indices in DataLoader(data, batch_size=16):
        b = torch.from_numpy(np.array(base[indices.numpy()]))
        e = torch.from_numpy(np.array(extra[indices.numpy()]))
        for a in GRID:
            error = ((1 - a) * b + a * e - target).abs()
            values[a].extend(per_mean(error, valid).tolist())
    return [
        dict(coefficient=a, shape_mae_m=float(np.mean(errors)))
        for a, errors in values.items()
    ]


def main():
    torch.set_num_threads(4)
    RUN.mkdir(parents=True, exist_ok=True)
    initial = Path(
        "runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed42_initB_flip/best.pt"
    )
    protocol = dict(
        base=str(initial),
        coefficients=GRID,
        families=["continued_distillation", "joint_view_shape"],
        sources=["none", "real", "vkitti"],
        selection="Scene18 only; compare real minimum against minima of both matched controls and the base; freeze before seeds 7/123 and test",
        outputs="weight interpolation: one network; output interpolation: two networks; do not conflate compute",
        test_scores_used=False,
    )
    (RUN / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    data = GeometryData("val")
    base = state(initial)
    model = StudentNet().cuda().eval()
    model.load_state_dict(base)
    base_prediction = predictions(model, data, RUN / "base_prediction.npy")
    results = []
    for family in protocol["families"]:
        for source in protocol["sources"]:
            if family == "continued_distillation":
                tag = f"rays_{source}_l0.1_base3e-05_seed42_kdD_norays"
                # The last checkpoint is shared in epoch across all sources.
                name = "last.pt"
            else:
                tag = f"rays_{source}_l0.1_base0.0003_seed42_kdD_norays_initB_view0.05"
                name = "best.pt"
            checkpoint = Path("runs/realcar_shape_v8") / tag / name
            extra = state(checkpoint)
            model.load_state_dict(extra)
            extra_prediction = predictions(
                model, data, RUN / f"{family}_{source}_prediction.npy"
            )
            output = output_scores(base_prediction, extra_prediction, data)
            weights = []
            for a in GRID:
                mixed = {k: (1 - a) * base[k] + a * extra[k] for k in base}
                model.load_state_dict(mixed)
                metrics = student_evaluate(model, data)
                weights.append(dict(coefficient=a, **metrics))
            result = dict(
                family=family,
                source=source,
                checkpoint=str(checkpoint),
                weight_interpolation=weights,
                output_interpolation=output,
            )
            results.append(result)
            (RUN / "results.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
            print(
                json.dumps(
                    dict(
                        family=family,
                        source=source,
                        best_weight=min(weights, key=lambda r: r["shape_mae_m"]),
                        best_output=min(output, key=lambda r: r["shape_mae_m"]),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
