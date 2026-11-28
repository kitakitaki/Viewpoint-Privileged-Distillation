"""One validation-driven refinement when output transfer misses the target."""

import json
import torch
from angle_distill_v5 import RUN, write_json
from train_feature_distill_v5 import train

if __name__ == "__main__":
    torch.set_num_threads(4)
    shared = json.loads((RUN / "shared_visual_selection.json").read_text())
    candidate = min(
        (r for r in shared["trials"] if r["kind"] == "structure"),
        key=lambda r: r["best_validation_shape_mae_m"],
    )
    strength = candidate["strength"]
    baseline = min(
        json.loads(line)["shape_mae_m"]
        for line in (RUN / "student_baseline_l0_seed42_initB_flip/history.jsonl")
        .read_text()
        .splitlines()
    )
    control = min(
        json.loads(line)["shape_mae_m"]
        for line in (
            RUN
            / f"student_plain_structure_l{strength:g}_seed42_initB_flip/history.jsonl"
        )
        .read_text()
        .splitlines()
    )
    if candidate["best_validation_shape_mae_m"] <= min(0.95 * baseline, 0.98 * control):
        write_json(
            RUN / "warped_affinity_selection.json",
            dict(
                skipped=True,
                reason="Shared-initialization output transfer met the pilot target",
                candidate=candidate,
            ),
        )
    else:
        trials = [
            train(
                mode,
                42,
                feature_strength=0.5,
                strength=strength,
                initialize="B",
                warped=True,
            )
            for mode in ("B", "D")
        ]
        write_json(
            RUN / "warped_affinity_selection.json",
            dict(
                trials=trials,
                selection="Scene18 only; original-image teacher, reflected student, transported spatial affinities",
            ),
        )
