"""Isolate teacher geometry while keeping the student's visual initialization."""

import torch
from angle_distill_v5 import train_student, RUN, write_json

if __name__ == "__main__":
    torch.set_num_threads(4)
    trials = []
    for kind, strength in [
        ("structure", 0.5),
        ("plain_structure", 0.1),
        ("structure", 0.1),
    ]:
        trials.append(train_student(kind, strength, 42, initialize="B", augment=True))
    write_json(
        RUN / "shared_visual_selection.json",
        dict(
            trials=trials,
            selection="Scene18 only; same B visual initialization, paired reflections, KD strengths 0.5 and 0.1",
            selected=min(trials, key=lambda r: r["best_validation_shape_mae_m"]),
        ),
    )
