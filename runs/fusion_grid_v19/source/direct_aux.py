"""Apply the original direct-shape auxiliary recipe to DA input crops."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import Dataset

from revision.common import SEEDS, read, write, sha256
from revision.train import CachedReal
import angle_distill_v5 as angle
import height_aligned_real_v11 as height
import ray_shape_v8 as recipe

VARIANTS = ("aux_none", "aux_road", "raw", "real_no_angle", "real")


def settings(variant):
    source = "none" if variant == "aux_none" else "vkitti" if variant == "aux_road" else "real"
    mode = "B" if variant == "real_no_angle" else "D"
    return source, mode, 0 if variant == "real_no_angle" else .05


def folder(root, variant, seed):
    source, mode, strength = settings(variant)
    tag = f"rays_{source}_l0.1_base0.0003_seed{seed}_kd{mode}_norays_initB"
    if strength:
        tag += "_view0.05"
    return root / "da/auxiliary" / variant / tag


class DARoad(Dataset):
    def __init__(self, split="train", relative=False):
        self.base = height.RoadData(split, relative)
        self.rows = self.base.rows
        self.x = np.load(f"data/depth_anything_v14/road/{split}_x.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        _, target, valid, _ = self.base[index]
        x = torch.from_numpy(np.array(self.x[index], dtype="float32"))
        x[5:] = 0
        return x, target, valid, index


def seal(root):
    path = root / "auxiliary_protocol.json"
    if path.exists():
        return
    sources = ["revision/direct_aux.py", "scripts/ray_shape_v8.py", "revision/train.py",
               "scripts/height_aligned_real_v11.py", "scripts/angle_distill_v5.py",
               "scripts/train_feature_distill_v5.py", "scripts/train_shape_refiner_v2.py"]
    snapshot = root / "auxiliary_source"
    snapshot.mkdir(parents=True, exist_ok=True)
    for source in sources:
        shutil.copyfile(source, snapshot / Path(source).name)
    write(path, dict(parameterization="centered(raw shape)", seeds=list(SEEDS), epochs=15,
        initialization="new direct-shape angle-free DA teacher", batch=16, auxiliary_batch=8,
        optimizer="AdamW", primary_lr=.0003, auxiliary_lr=.0001, scheduler="15-epoch cosine",
        distillation_geometry=.1, feature_affinity=.5, relative_shape=.1, angle_loss=.05,
        fusion=.25, selection="Scene18 minimum including epoch0", shared_distance=False,
        source_hashes={source:sha256(source) for source in sources},
        training_cudnn_tf32="True for original main auxiliary arms; False for raw/no-angle, matching reused weak controls",
        evaluation_cudnn_tf32=False))


def train(root):
    assert read(root / "validation_decision.json")["adopt"], "The Scene18 adoption rule was not met"
    seal(root)
    height.RUN = root / "auxiliary_setup"
    height.prepare()
    recipe.RoadData = DARoad
    angle.RUN = root / "da"
    write(root / "auxiliary_index.json", {
        str(seed):{variant:str(folder(root, variant, seed) / "best.pt") for variant in VARIANTS}
        for seed in SEEDS})
    for seed in SEEDS:
        for variant in VARIANTS:
            destination = folder(root, variant, seed)
            if (destination / "complete.json").exists():
                continue
            source, mode, strength = settings(variant)
            recipe.RUN = root / "da/auxiliary" / variant
            recipe.RUN.mkdir(parents=True, exist_ok=True)
            if source == "real":
                data = CachedReal("da", raw=variant == "raw")
                recipe.RealData = lambda: data
                write(recipe.RUN / "geometric_angles.json", dict(rows=data.rows))
            torch.backends.cudnn.allow_tf32 = variant not in ("raw", "real_no_angle")
            result = recipe.train(seed=seed, source=source, strength=.1, epochs=15,
                base_rate=.0003, distill=True, rays=False, initialize="B",
                angle_strength=strength, teacher_mode=mode,
                initial_checkpoint=root / f"da/teacher_B_seed{seed}/best.pt",
                teacher_root=root / "da")
            assert destination.name == result["tag"]
            write(destination / "complete.json", result)
            write(root / "progress.json", dict(stage="auxiliary", seed=seed, method=variant))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/direct_v18"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(args.run_root)


if __name__ == "__main__":
    main()
