"""Test joint RGB-D reprojection against the frozen matched v11 controls."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import Dataset

import evaluate_fusion_v8 as evaluation
import ray_shape_v8 as recipe
from fusion_student_v8 import FusedStudent, base_folder, load_five_input
from height_aligned_real_v11 import RoadData

ROOT = Path("runs/reprojected_real_v12")
DATA = Path("data/reprojected_real_v12")


class ReprojectedData(Dataset):
    def __init__(self):
        self.rows = json.loads((DATA / "rows.json").read_text(encoding="utf-8"))
        self.indices = list(range(len(self.rows)))
        self.x = np.load(DATA / "train_x.npy", mmap_mode="r")
        self.z = np.load(DATA / "train_z.npy", mmap_mode="r")
        self.v = np.load(DATA / "train_valid.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x, z, v = (
            torch.from_numpy(np.array(a[i], dtype="float32"))
            for a in (self.x, self.z, self.v)
        )
        return x, z, v, i


def main():
    torch.set_num_threads(4)
    rows = json.loads((DATA / "rows.json").read_text(encoding="utf-8"))
    assert len(rows) == 466 and len({r["car"] for r in rows}) == 18
    raw_angles = json.loads(
        Path("runs/height_aligned_v11/raw/geometric_angles.json").read_text()
    )["rows"]
    assert [(r["car"], r["frame"], r["alpha_rad"]) for r in rows] == [
        (r["car"], r["frame"], r["alpha_rad"]) for r in raw_angles
    ]
    (ROOT / "geometric_angles.json").write_text(
        json.dumps(dict(rows=rows), indent=2), encoding="utf-8"
    )
    hashes = {}
    for path in (
        Path(__file__),
        Path("scripts/ray_shape_v8.py"),
        Path("scripts/prepare_reprojected_real_v12.py"),
        Path("scripts/height_aligned_real_v11.py"),
    ):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    protocol = dict(
        purpose="align RGB, measured geometry and frozen RGB depth prior with road camera height",
        seed=42,
        real_training_cars=18,
        auxiliary_images=466,
        controls="reuse completed v11 none, extra-road and raw-real arms with identical training recipe, seed, primary order, auxiliary sampler length, view labels, initial weights and .25 fusion",
        renderer="six neighboring train captures per car/view; nearest-depth splats; filled geometry carries RGB only; measured confidence-2 points alone supervise relative depth",
        compositing="training road backgrounds; old-car pixels replaced by nearest background; projected scene depth determines foreground occlusion",
        geometry="reference car length taken from training road placement; horizontal camera optical axis; original real alpha distribution retained",
        training="unchanged ray_shape_v8.train, primary16+aux8, B initialization, D geometry .1 and affinity .5, shape auxiliary .1, view cosine .05, 15 epochs cosine LR .0003/head .0001",
        selection="Scene18 only; all previously scored road/scanner/KITTI conditions are diagnostics; 30-deg-right and overcast remain unscored",
        inference_inputs=["RGB", "D0/80", "mask"],
        inference_renderer=False,
        source_hashes=hashes,
    )
    (ROOT / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    recipe.RUN, recipe.RoadData, recipe.RealData = ROOT, RoadData, ReprojectedData
    result = recipe.train(
        seed=42,
        source="real",
        strength=0.1,
        epochs=15,
        base_rate=0.0003,
        distill=True,
        rays=False,
        initialize="B",
        angle_strength=0.05,
    )
    folder = ROOT / result["tag"]
    for path in (Path(__file__), Path("scripts/prepare_reprojected_real_v12.py")):
        shutil.copy2(path, folder / path.name)
    (ROOT / "pilot_seed42.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    def deployed(seed, source):
        model = FusedStudent(None)
        model.base = load_five_input(base_folder(seed))
        model.extra = load_five_input(folder)
        return model

    torch.backends.cudnn.allow_tf32 = False
    evaluation.FusedStudent, evaluation.ROOT = deployed, ROOT
    score = evaluation.score(42, "real_reprojected", "val", device="cuda")
    comparison = {"real_reprojected": score}
    for variant in ("none", "vkitti_level", "real_raw", "real_level"):
        path = (
            Path("runs/height_aligned_v11/frozen_fusion")
            / f"{variant}_seed42/eval_val.json"
        )
        comparison[variant] = json.loads(path.read_text())
    (ROOT / "validation_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    print(
        "FROZEN_FUSION_COMPARISON",
        json.dumps({name: r["shape_mae_m"] for name, r in comparison.items()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
