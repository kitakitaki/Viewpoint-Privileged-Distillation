"""Verify finished confirmation training, then score the frozen fusion recipe."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from evaluate_fusion_v8 import score
from fusion_student_v8 import ROOT, candidate_folder

SEEDS = (42, 7, 123)
SOURCES = ("base", "none", "real", "vkitti")


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    protocol = json.loads(
        (ROOT / "confirmation_protocol.json").read_text(encoding="utf-8")
    )
    evidence = []
    for seed in SEEDS:
        for source in SOURCES[1:]:
            folder = candidate_folder(seed, source)
            checkpoint = torch.load(
                folder / "last.pt", weights_only=False, map_location="cpu"
            )
            assert checkpoint["epoch"] == 15
            assert checkpoint["seed"] == seed and checkpoint["source"] == source
            assert (
                checkpoint["angle_strength"] == 0.05 and checkpoint["strength"] == 0.1
            )
            assert checkpoint["distill"] and not checkpoint["rays"]
            digest = hashlib.sha256(
                (folder / "ray_shape_v8.py").read_bytes()
            ).hexdigest()
            if seed in protocol["confirmation_seeds"]:
                assert digest == protocol["training_source_sha256"]
            evidence.append(
                dict(
                    seed=seed,
                    source=source,
                    final_epoch=checkpoint["epoch"],
                    training_source_sha256=digest,
                )
            )
    write("confirmation_training_audit.json", evidence)
    validation = []
    for seed in SEEDS:
        for source in SOURCES:
            validation.append(score(seed, source, "val"))
    means = {
        source: float(
            np.mean([r["shape_mae_m"] for r in validation if r["source"] == source])
        )
        for source in SOURCES
    }
    improved = {
        source: sum(
            next(
                r["shape_mae_m"]
                for r in validation
                if r["seed"] == s and r["source"] == "real"
            )
            < next(
                r["shape_mae_m"]
                for r in validation
                if r["seed"] == s and r["source"] == source
            )
            for s in SEEDS
        )
        for source in ("base", "none", "vkitti")
    }
    proceed = all(
        means["real"] < means[source] and improved[source] >= 2 for source in improved
    )
    decision = dict(
        means=means,
        real_improved_seeds=improved,
        proceed_to_frozen_evaluation=proceed,
        coefficient=0.25,
        selection="frozen before seeds 7 and 123; no confirmation coefficient search",
        results=validation,
    )
    write("confirmation_validation.json", decision)
    print("VALIDATION", json.dumps(decision), flush=True)
    if not proceed:
        return
    root = Path("data/vkitti2_view15right_holdout")
    if not (root / "vehicles.json").exists():
        subprocess.run(
            [
                sys.executable,
                "scripts/prepare_v5_right_camera.py",
                "--condition",
                "15-deg-right",
                "--camera",
                "0",
                "--root",
                str(root),
                "--run",
                str(ROOT),
            ],
            check=True,
        )
    results = []
    for split in ("test", "right", "view15right"):
        for seed in SEEDS:
            for source in SOURCES:
                results.append(
                    score(
                        seed,
                        source,
                        split,
                        save_shapes=(seed == 42 and split == "test"),
                    )
                )
                write("frozen_holdout_results.json", results)


if __name__ == "__main__":
    main()
