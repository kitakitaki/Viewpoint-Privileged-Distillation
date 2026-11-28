"""Freeze the successful pilot and repeat all matched arms on new seeds."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import torch

import evaluate_fusion_v8 as evaluation
import height_aligned_real_v11 as height
import ray_shape_v8 as recipe
from fusion_student_v8 import FusedStudent, base_folder, load_five_input
from train_reprojected_real_v12 import ReprojectedData, ROOT


def main():
    torch.set_num_threads(4)
    training_tf32 = torch.backends.cudnn.allow_tf32
    snapshot = ROOT / "frozen_sources"
    snapshot.mkdir(exist_ok=True)
    hashes = {}
    for name in (
        "confirm_reprojected_real_v12.py",
        "train_reprojected_real_v12.py",
        "prepare_reprojected_real_v12.py",
        "ray_shape_v8.py",
        "height_aligned_real_v11.py",
    ):
        path = Path("scripts") / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copy2(path, snapshot / name)
    protocol = dict(
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        pilot_seed=42,
        confirmation_seeds=[7, 123],
        sources=["none", "vkitti", "real"],
        epochs=15,
        fusion_coefficient=0.25,
        source_hashes=hashes,
        training_cudnn_tf32=training_tf32,
        selection="Best per-arm Scene18 checkpoint, inherited fixed output fusion; no new hyperparameter search",
        matched="Same B initialization by seed, frozen D teacher, primary road order, flips, steps, optimizer, main and auxiliary batch counts; real dataset maintains all 466 source labels in original order",
        auxiliary="No auxiliary loss / height-aligned extra road / jointly reprojected real RGB and depth",
        fresh_conditions=["Scene20/30-deg-right/Camera_0", "Scene20/overcast/Camera_0"],
        prior_diagnostics=[
            "Scene20 clone left and right",
            "Scene20 15-deg-left and right",
            "held-out scanner cars",
            "KITTI laser audit",
        ],
        next_gate="Compare three-seed validation means against both matched controls before opening fresh conditions",
    )
    (ROOT / "confirmation_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    height.RUN = ROOT / "controls_setup"
    height.prepare()
    recipe.RUN, recipe.RoadData, recipe.RealData = (
        ROOT,
        height.RoadData,
        ReprojectedData,
    )
    results = []
    for seed in (7, 123):
        for source in ("none", "vkitti", "real"):
            torch.backends.cudnn.allow_tf32 = training_tf32
            result = recipe.train(
                seed=seed,
                source=source,
                strength=0.1,
                epochs=15,
                base_rate=0.0003,
                distill=True,
                rays=False,
                initialize="B",
                angle_strength=0.05,
            )
            folder = ROOT / result["tag"]
            per_run = json.loads((folder / "protocol.json").read_text())
            per_run.pop("sealed", None)
            per_run["sealed_conditions"] = protocol["fresh_conditions"]
            per_run["confirmation_protocol"] = "../confirmation_protocol.json"
            (folder / "protocol.json").write_text(
                json.dumps(per_run, indent=2), encoding="utf-8"
            )

            def deployed(model_seed, model_source):
                model = FusedStudent(None)
                model.base = load_five_input(base_folder(model_seed))
                model.extra = load_five_input(folder)
                return model

            torch.backends.cudnn.allow_tf32 = False
            evaluation.FusedStudent, evaluation.ROOT = deployed, ROOT
            metrics = evaluation.score(seed, source, "val", device="cuda")
            results.append(dict(training=result, fusion=metrics))
            (ROOT / "confirmation_progress.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
    print("CONFIRMATION_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
