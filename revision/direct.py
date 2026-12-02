"""Train DA shape teachers/students with the original weak-prior recipe."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import Dataset

from revision.common import SEEDS, RUN as REFERENCE, read, write, sha256
from revision import evaluate

import angle_distill_v5 as angle
import train_feature_distill_v5 as feature
from train_shape_refiner import VehicleShapeDataset as OriginalObservation
from train_two_dataset_v3 import centre

CORE = ("base", "direct", "student0", "angle")
SOURCES = ["revision/direct.py", "scripts/angle_distill_v5.py",
           "scripts/train_feature_distill_v5.py", "scripts/train_shape_refiner.py",
           "scripts/train_shape_refiner_v2.py", "scripts/train_two_dataset_v3.py",
           "revision/evaluate.py", "revision/summarize.py"]


class DAObservation(Dataset):
    """Keep original RGB/labels; replace only the depth-prior input and residual target."""

    def __init__(self, split, mode, use_cache=True):
        self.original = OriginalObservation(split, mode, use_cache)
        self.rows = self.original.rows
        self.x = np.load(f"data/depth_anything_v14/road/{split}_x.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        original_x, old_residual, valid, old_prior = self.original[index]
        x = torch.from_numpy(np.array(self.x[index], dtype="float32"))
        x[5:] = original_x[5:]
        prior = x[3] * 80
        residual = centre((old_residual + old_prior - prior)[None], valid[None].float())[0]
        return x, residual, valid, prior


def core_folder(root, method, seed):
    names = dict(direct=f"student_baseline_l0_seed{seed}_initB_flip",
                 student0=f"student_warpB_f0.5_l0.1_seed{seed}_initB_flip",
                 angle=f"student_warpD_f0.5_l0.1_seed{seed}_initB_flip")
    return root / "da" / names[method]


def paths(root, prior, seed):
    if prior == "weak":
        return evaluate.checkpoints("weak", seed)
    values = {method: core_folder(root, method, seed) / "best.pt" for method in CORE[1:]}
    if (root / "auxiliary_index.json").exists():
        values.update({method: Path(path) for method, path in
                       read(root / "auxiliary_index.json")[str(seed)].items()})
    return values


def load_shape(path, prior):
    return evaluate.load(path, "weak")


def preflight(root):
    differences = []
    for split in ("train", "val"):
        weak, strong = OriginalObservation(split, "D"), DAObservation(split, "D")
        assert len(weak) == len(strong)
        for index in (0, len(weak)//2, len(weak)-1):
            wx, wr, wv, wp = weak[index]
            dx, dr, dv, dp = strong[index]
            assert torch.equal(wx[:3], dx[:3]) and torch.equal(wx[4:], dx[4:])
            assert torch.equal(wv, dv)
            difference = (centre((wr+wp)[None], wv[None].float()) -
                          centre((dr+dp)[None], dv[None].float())).abs().max().item()
            assert difference < 2e-5
            differences.append(difference)
    write(root / "preflight.json", dict(shared_rgb_masks_angles_and_reference_shapes=True,
          maximum_centered_target_difference_m=max(differences), train_crops=3382, validation_crops=995))


def seal(root):
    if (root / "protocol.json").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    snapshot = root / "source"
    snapshot.mkdir(exist_ok=True)
    for source in SOURCES:
        shutil.copyfile(source, snapshot / Path(source).name)
    write(root / "protocol.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
        parameterization="centered(raw depth shape) for both priors", seeds=list(SEEDS),
        core_epochs=15, optimizer="AdamW", core_lr=.0003, core_lr_schedule="constant",
        core_batch=16, teacher_initialization="same seed, random weights, zero output layer",
        student_initialization="angle-free teacher of the same seed",
        student_reflection_probability=.5, distillation_geometry=.1, feature_affinity=.5,
        core_checkpoint_selection="lowest Scene18 shape MAE, epochs1..15",
        training_cudnn_tf32=True, evaluation_cudnn_tf32=False,
        adoption_rule="Mean Scene18 checkpoint MAE over direct/student0/angle and all three DA seeds must decrease versus residual_v17 DA",
        test_used_for_selection=False, weak_checkpoints="reuse original direct-shape models",
        fixed_prior_sha256=sha256("runs/depth_baseline_v1/best.pt"),
        inputs={p:sha256(p) for p in ["data/manifests/frames.csv", "data/manifests/vehicles.csv",
                "runs/revision_v15/kitti/vehicles.json", "runs/revision_v15/scene20/vehicles.json"]},
        source_hashes={p:sha256(p) for p in SOURCES},
        reused_weak_checkpoints={str(p):sha256(p) for seed in SEEDS
            for p in evaluate.checkpoints("weak", seed).values()}))


def train_core(root):
    angle.RUN = feature.RUN = root / "da"
    angle.VehicleShapeDataset = DAObservation
    angle.RUN.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = True
    for seed in SEEDS:
        for mode in ("B", "D"):
            folder = angle.RUN / f"teacher_{mode}_seed{seed}"
            if not (folder / "complete.json").exists():
                started = time.monotonic()
                angle.reproduce_one(mode, seed)
                write(folder / "complete.json", dict(seed=seed, mode=mode, epochs=15,
                      elapsed_seconds=time.monotonic()-started))
            write(root / "progress.json", dict(stage="core", seed=seed, method="teacher"+mode))
        for method in CORE[1:]:
            folder = core_folder(root, method, seed)
            if not (folder / "complete.json").exists():
                if method == "direct":
                    result = angle.train_student("baseline", 0., seed, initialize="B", augment=True)
                else:
                    result = feature.train("B" if method == "student0" else "D", seed,
                        feature_strength=.5, strength=.1, initialize="B", warped=True,
                        output_root=angle.RUN, teacher_root=angle.RUN)
                write(folder / "complete.json", result)
            write(root / "progress.json", dict(stage="core", seed=seed, method=method))


def validation_gate(root):
    rows = []
    reference_file = root / "reference_validation.json"
    reference = ({(r["seed"], r["method"]):r for r in read(reference_file)["rows"]}
                 if reference_file.exists() else {})
    for seed in SEEDS:
        for method in CORE[1:]:
            old_path = evaluate.checkpoints("da", seed)[method]
            new_path = core_folder(root, method, seed) / "best.pt"
            new = torch.load(new_path, map_location="cpu", weights_only=False)
            if (seed, method) in reference:
                old_value = reference[seed, method]["reference_shape_mae_m"]
                old_hash = reference[seed, method]["reference_checkpoint_sha256"]
            else:
                old_value = torch.load(old_path, map_location="cpu", weights_only=False)["validation_shape_mae_m"]
                old_hash = sha256(old_path)
            rows.append(dict(seed=seed, method=method,
                reference_shape_mae_m=old_value,
                candidate_shape_mae_m=new["validation"]["shape_mae_m"],
                reference_checkpoint_sha256=old_hash, candidate_checkpoint_sha256=sha256(new_path)))
    first = float(np.mean([r["reference_shape_mae_m"] for r in rows]))
    second = float(np.mean([r["candidate_shape_mae_m"] for r in rows]))
    result = dict(reference_mean_m=first, candidate_mean_m=second, adopt=second < first,
                  selection_split="Scene18 only", observations=rows)
    write(root / "validation_decision.json", result)
    print("VALIDATION_DECISION", result, flush=True)
    return result["adopt"]


def score(root, methods):
    torch.backends.cudnn.allow_tf32 = False
    for split, source in (("kitti", "pred"), ("scene20", "pred"), ("scene20", "gt")):
        selected = methods if split == "kitti" else [m for m in methods if m in evaluate.MAIN]
        evaluate.score("da", split, source, selected, output_root=root,
            checkpoint_provider=lambda prior, seed: paths(root, prior, seed), model_loader=load_shape)
        condition = f"{split}_{source}"
        for method in selected:
            names = ["base.json"] if method == "base" else [f"{method}_seed{seed}.json" for seed in SEEDS]
            for name in names:
                origin = REFERENCE / f"evaluation/weak/{condition}/{name}"
                target = root / f"evaluation/weak/{condition}/{name}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--stage", choices=("preflight", "core", "score-core"), default="core")
    args = parser.parse_args()
    torch.set_num_threads(4)
    seal(args.run_root)
    if args.stage in ("preflight", "core"):
        preflight(args.run_root)
    if args.stage == "core":
        train_core(args.run_root)
        validation_gate(args.run_root)
    elif args.stage == "score-core":
        score(args.run_root, list(CORE))


if __name__ == "__main__":
    main()
