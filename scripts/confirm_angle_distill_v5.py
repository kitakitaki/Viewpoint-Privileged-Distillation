"""Select on validation, repeat two seeds, freeze, then evaluate both cameras."""

import json
from pathlib import Path

import torch

from angle_distill_v5 import RUN, train_student, write_json
from train_feature_distill_v5 import train as train_features
from evaluate_angle_distill_v5 import score


def validation(folder):
    history = [
        json.loads(line)
        for line in (RUN / folder / "history.jsonl").read_text().splitlines()
    ]
    return min(row["shape_mae_m"] for row in history)


def main():
    torch.set_num_threads(4)
    candidates = []
    for strength, initialize in [(0.5, None), (0.5, "D"), (0.5, "B"), (0.1, "B")]:
        suffix = f"_init{initialize}" if initialize else ""
        angle = f"student_structure_l{strength:g}_seed{{seed}}{suffix}_flip"
        control_suffix = "_initB" if initialize else ""
        plain = (
            f"student_plain_structure_l{strength:g}_seed{{seed}}{control_suffix}_flip"
        )
        candidates.append(
            dict(
                family="cached",
                strength=strength,
                initialize=initialize,
                angle=angle,
                plain=plain,
            )
        )
    for family, feature in [("online", 0.1), ("warp", 0.5)]:
        for path in RUN.glob(f"student_{family}D_f{feature:g}_l*_seed42_initB_flip"):
            strength = float(path.name.split("_l")[1].split("_")[0])
            angle = path.name.replace("seed42", "seed{seed}")
            candidates.append(
                dict(
                    family=family,
                    feature=feature,
                    strength=strength,
                    initialize="B",
                    angle=angle,
                    plain=angle.replace(f"{family}D", f"{family}B"),
                )
            )
    for candidate in candidates:
        candidate["pilot_validation"] = validation(candidate["angle"].format(seed=42))
    chosen = min(candidates, key=lambda r: r["pilot_validation"])
    write_json(
        RUN / "confirmation_recipe.json",
        dict(
            candidates=candidates,
            chosen=chosen,
            selection="Seed-42 Scene18 validation only; recipe fixed before confirmation seeds",
        ),
    )
    print("selected", json.dumps(chosen), flush=True)
    for seed in (7, 123):
        for mode in ("B", "D"):
            if chosen["family"] == "cached":
                train_student(
                    "plain_structure" if mode == "B" else "structure",
                    chosen["strength"],
                    seed,
                    initialize=("B" if mode == "B" and chosen["initialize"] else chosen["initialize"]),
                    augment=True,
                )
            else:
                train_features(
                    mode,
                    seed,
                    feature_strength=chosen["feature"],
                    strength=chosen["strength"],
                    initialize="B",
                    warped=chosen["family"] == "warp",
                )
    models = dict(
        baseline="student_baseline_l0_seed{seed}_initB_flip",
        plain=chosen["plain"],
        angle=chosen["angle"],
    )
    freeze = dict(
        date="2026-11-25",
        models=models,
        chosen=chosen,
        selection="Scene18 only; no student test or right-camera scores used for recipe selection",
        recipe_frozen_before_confirmation=True,
        evaluation_frozen_before_test=True,
    )
    write_json(RUN / "frozen_selection.json", freeze)
    for seed in (42, 7, 123):
        for pattern in models.values():
            folder = RUN / pattern.format(seed=seed)
            for split in ("val", "test", "right"):
                score(folder, split, save_shapes=seed == 42 and split == "test")


if __name__ == "__main__":
    main()
