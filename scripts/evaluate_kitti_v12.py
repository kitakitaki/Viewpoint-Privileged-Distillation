"""Previously reported KITTI diagnostic with the validation-frozen v12 models."""

import shutil
from pathlib import Path

import evaluate_kitti_real_transfer as evaluation
from fusion_student_v12 import ROOT, load_student

if __name__ == "__main__":
    output = ROOT / "kitti_diagnostic"
    output.mkdir(exist_ok=True)
    shutil.copy2(
        Path("runs/kitti_real_evaluation/vehicles.json"), output / "vehicles.json"
    )
    evaluation.RUN = output
    evaluation.FusedStudent = load_student
    original_score = evaluation.score
    evaluation.score = lambda seed, source: original_score(
        seed,
        source,
        model_selection="Frozen v12; previously reported KITTI diagnostic; no KITTI training or selection",
    )
    evaluation.main()
