"""Retain or replace the previous recipe on validation, then unseal view15."""

import json
from pathlib import Path
import torch

from angle_distill_v5 import write_json
from train_feature_distill_v5 import train
from evaluate_angle_distill_v5 import score
import analyze_angle_distill_v5 as analysis

ROOT = Path("runs/angle_distill_v6")
PREVIOUS = Path("runs/angle_distill_v5")


def main():
    torch.set_num_threads(4)
    pilot = json.loads((ROOT / "pilot_selection.json").read_text())
    previous = json.loads((PREVIOUS / "frozen_selection.json").read_text())
    old_score = json.loads((PREVIOUS / "confirmation_recipe.json").read_text())[
        "chosen"
    ]["pilot_validation"]
    candidate = pilot["selected"]
    use_new = candidate["best_validation_shape_mae_m"] < old_score
    if use_new:
        weight = candidate["feature_strength"]
        angle = candidate["tag"].replace("seed42", "seed{seed}")
        models = dict(
            baseline="../angle_distill_v5/" + previous["models"]["baseline"],
            plain=angle.replace("centerD", "centerB"),
            angle=angle,
        )
    else:
        models = {
            label: "../angle_distill_v5/" + pattern
            for label, pattern in previous["models"].items()
        }
    frozen = dict(
        date="2026-11-25",
        models=models,
        extra_splits=["view15"],
        new_centered_recipe_selected=use_new,
        pilot_candidate=candidate,
        previous_validation=old_score,
        selection="Scene18 only; decision frozen before evaluating the 15-deg-left camera heading",
    )
    write_json(ROOT / "frozen_selection.json", frozen)
    if use_new:
        for seed in (7, 123):
            for mode in ("B", "D"):
                train(
                    mode,
                    seed,
                    feature_strength=weight,
                    strength=0.1,
                    initialize="B",
                    warped=True,
                    centered=True,
                    output_root=ROOT,
                )
    for seed in (42, 7, 123):
        for pattern in models.values():
            folder = ROOT / pattern.format(seed=seed)
            for split in ("val", "test", "right", "view15"):
                if not (folder / f"eval_{split}.json").exists():
                    score(folder, split)
    analysis.RUN = ROOT
    analysis.main()


if __name__ == "__main__":
    main()
