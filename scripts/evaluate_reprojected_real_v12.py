"""Audit confirmation training and apply the predeclared validation gate."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import evaluate_fusion_v8 as evaluation
from evaluate_angle_distill_v5 import RightCameraData
from fusion_student_v12 import ROOT, candidate_folder, load_student

SEEDS = (42, 7, 123)
SOURCES = ("base", "none", "vkitti", "real")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def audit_training():
    protocol = read(ROOT / "confirmation_protocol.json")
    evidence = []
    for name, digest in protocol["source_hashes"].items():
        assert (
            hashlib.sha256((ROOT / "frozen_sources" / name).read_bytes()).hexdigest()
            == digest
        )
        assert (
            hashlib.sha256((Path("scripts") / name).read_bytes()).hexdigest() == digest
        )
    for seed in SEEDS:
        for source in SOURCES[1:]:
            folder = candidate_folder(seed, source)
            last = torch.load(
                folder / "last.pt", map_location="cpu", weights_only=False
            )
            best = torch.load(
                folder / "best.pt", map_location="cpu", weights_only=False
            )
            assert last["epoch"] == 15 and 0 <= best["epoch"] <= 15
            assert last["source"] == source and last["seed"] == seed
            assert last["distill"] and not last["rays"] and last["initialize"] == "B"
            assert last["strength"] == 0.1 and last["angle_strength"] == 0.05
            assert last["base_rate"] == 0.0003
            digest = hashlib.sha256(
                (folder / "ray_shape_v8.py").read_bytes()
            ).hexdigest()
            assert digest == protocol["source_hashes"]["ray_shape_v8.py"]
            evidence.append(
                dict(
                    seed=seed,
                    source=source,
                    folder=str(folder),
                    final_epoch=last["epoch"],
                    selected_epoch=best["epoch"],
                    validation=best["validation"],
                    best_sha256=hashlib.sha256(
                        (folder / "best.pt").read_bytes()
                    ).hexdigest(),
                )
            )
    write("confirmation_training_audit.json", evidence)


def configure():
    original_dataset = evaluation.dataset
    roots = dict(
        view30right="data/vkitti2_view30right_holdout",
        overcast="data/vkitti2_overcast_holdout",
    )
    evaluation.dataset = lambda split: (
        RightCameraData(roots[split]) if split in roots else original_dataset(split)
    )
    evaluation.FusedStudent, evaluation.ROOT = load_student, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    audit_training()
    configure()
    validation = [
        evaluation.score(seed, source, "val") for seed in SEEDS for source in SOURCES
    ]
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
        for source in SOURCES[:-1]
    }
    proceed = all(means["real"] < means[source] for source in ("none", "vkitti"))
    decision = dict(
        mean_shape_mae_m=means,
        improved_seeds=improved,
        proceed_to_fresh_evaluation=proceed,
        gate="three-seed Scene18 means lower than both matched controls",
        coefficient=0.25,
        results=validation,
    )
    write("confirmation_validation.json", decision)
    print("VALIDATION_DECISION", json.dumps(decision), flush=True)
    if args.validation_only or not proceed:
        return
    results = []
    splits = ("view30right", "overcast") + (
        ("test", "right", "view15right") if args.diagnostics else ()
    )
    for split in splits:
        for seed in SEEDS:
            for source in SOURCES:
                results.append(
                    evaluation.score(
                        seed,
                        source,
                        split,
                        save_shapes=(seed == 42 and split == "test"),
                    )
                )
                write("frozen_holdout_results.json", results)


if __name__ == "__main__":
    main()
