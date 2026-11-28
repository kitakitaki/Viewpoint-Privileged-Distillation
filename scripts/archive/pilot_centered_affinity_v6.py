"""Validation-only pilot of instance-centered spatial affinity transfer."""

import json
from pathlib import Path
import torch
from angle_distill_v5 import write_json
from train_feature_distill_v5 import train

if __name__ == "__main__":
    torch.set_num_threads(4)
    root = Path("runs/angle_distill_v6")
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        date="2026-11-25",
        teacher_source="runs/angle_distill_v5",
        modification="Subtract the masked instance mean at each feature channel before spatial affinity",
        diagnostic="D decoder common feature energy fraction 0.8447 on 64 fixed training crops",
        geometric_distillation_weight=0.1,
        feature_weights=[0.1, 0.3],
        student_initialization="Same no-angle B teacher checkpoint in all groups",
        selection="Seed-42 Scene18 only; v5 test results are not recipe-selection inputs",
        additional_confirmation="Scene20 15-deg-left Camera_0, unscored until the final recipe is frozen",
        targets=dict(
            relative_gain_vs_direct=0.05,
            relative_gain_vs_plain=0.02,
            majority_seeds=True,
        ),
    )
    write_json(root / "protocol.json", protocol)
    trials = [
        train(
            "D",
            42,
            feature_strength=weight,
            strength=0.1,
            initialize="B",
            warped=True,
            centered=True,
            output_root=root,
        )
        for weight in (0.1, 0.3)
    ]
    selected = min(trials, key=lambda r: r["best_validation_shape_mae_m"])
    trials.append(
        train(
            "B",
            42,
            feature_strength=selected["feature_strength"],
            strength=0.1,
            initialize="B",
            warped=True,
            centered=True,
            output_root=root,
        )
    )
    write_json(
        root / "pilot_selection.json",
        dict(trials=trials, selected=selected, selection="Scene18 validation only"),
    )
