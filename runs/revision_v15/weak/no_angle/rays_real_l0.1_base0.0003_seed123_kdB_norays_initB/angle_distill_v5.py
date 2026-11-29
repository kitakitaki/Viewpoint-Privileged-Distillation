"""Reproduce v2 viewpoint teachers, then distill dense geometry to RGB students."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from train_shape_refiner import VehicleShapeDataset
from train_shape_refiner_v2 import GlobalShapeNet, gradient_error
from train_two_dataset_v3 import centre, per_mean

RUN = Path("runs/angle_distill_v5")
BATCH = 16
EPOCHS = 15


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def log(folder, record):
    with (folder / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(folder.name, json.dumps(record), flush=True)


@torch.no_grad()
def legacy_evaluate(model, loader):
    model.eval()
    errors = []
    for x, target, valid, _ in loader:
        x, target, mask = x.cuda(), target.cuda(), valid.cuda().float()
        error = model(x, mask) - target
        errors.extend(per_mean(error.abs(), mask).tolist())
    return float(np.mean(errors))


def reproduce_one(mode, seed):
    """Match the original v2 training, including its original loss/centering."""
    folder = RUN / f"teacher_{mode}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    train = DataLoader(
        VehicleShapeDataset("train", mode), batch_size=BATCH, shuffle=True
    )
    val = DataLoader(VehicleShapeDataset("val", mode), batch_size=BATCH)
    model = GlobalShapeNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for x, target, valid, _ in train:
            x, target, mask = x.cuda(), target.cuda(), valid.cuda().float()
            error = model(x, mask) - target
            loss = (error.abs() * mask).sum() / mask.sum() + 2 * gradient_error(
                error, mask
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        score = legacy_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                train_loss=float(np.mean(losses)),
                validation_shape_mae_m=score,
            ),
        )
        if score < best:
            best = score
            torch.save(
                dict(
                    model=model.state_dict(),
                    mode=mode,
                    seed=seed,
                    epoch=epoch,
                    validation_shape_mae_m=score,
                ),
                folder / "best.pt",
            )


class GeometryData(Dataset):
    """Same cached samples, with zero angle input and depth-shape targets."""

    def __init__(self, split):
        self.base = VehicleShapeDataset(split, "B")
        self.rows = self.base.rows

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, residual, valid, coarse = self.base[index]
        valid = valid.float()
        truth_shape = centre(residual + coarse, valid)
        return x, truth_shape, valid, index


class StudentNet(GlobalShapeNet):
    """Angle-free depth path. Mask input uses no reference depth validity."""

    def shape_forward(self, x):
        x = x.clone()
        x[:, 5:] = 0
        mask = x[:, 4]
        correction = super().forward(x, mask)
        return correction + centre(x[:, 3] * 80, mask)


def load_teacher(mode, seed, root=None):
    checkpoint = torch.load(
        (root or RUN) / f"teacher_{mode}_seed{seed}/best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = GlobalShapeNet().cuda().eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


@torch.no_grad()
def cache_teacher(mode, seed, split):
    model, checkpoint = load_teacher(mode, seed)
    dataset = VehicleShapeDataset(split, mode)
    folder = RUN / f"teacher_{mode}_seed{seed}"
    cached = np.lib.format.open_memmap(
        folder / f"shape_{split}.npy",
        mode="w+",
        dtype="float32",
        shape=(len(dataset), 128, 128),
    )
    errors, flat, raw_validity = [], [], []
    start = 0
    for x, residual, valid, coarse in DataLoader(dataset, batch_size=BATCH):
        x, residual, mask = x.cuda(), residual.cuda(), valid.cuda().float()
        correction = model(x, mask)
        shape = correction + centre(x[:, 3] * 80, mask)
        target = residual + centre(x[:, 3] * 80, mask)
        cached[start : start + len(x)] = shape.cpu().numpy()
        errors.extend(per_mean((shape - target).abs(), mask).tolist())
        flat.extend(per_mean(target.abs(), mask).tolist())
        raw_validity.extend(
            (
                (x[:, 4] - mask).abs().sum((1, 2)) / x[:, 4].sum((1, 2)).clamp_min(1)
            ).tolist()
        )
        start += len(x)
    cached.flush()
    summary = dict(
        mode=mode,
        seed=seed,
        split=split,
        checkpoint_epoch=checkpoint["epoch"],
        observations=len(dataset),
        shape_mae_m=float(np.mean(errors)),
        flat_shape_mae_m=float(np.mean(flat)),
        mean_mask_fraction_excluded_by_depth_validity=float(np.mean(raw_validity)),
    )
    write_json(folder / f"scores_{split}.json", summary)
    print("teacher", json.dumps(summary), flush=True)
    return summary


@torch.no_grad()
def student_evaluate(model, dataset):
    model.eval()
    errors, gradients = [], []
    for x, target, valid, _ in DataLoader(dataset, batch_size=BATCH):
        x, target, mask = x.cuda(), target.cuda(), valid.cuda()
        error = centre(model.shape_forward(x), mask) - target
        errors.extend(per_mean(error.abs(), mask).tolist())
        gradients.append(gradient_error(error, mask).item())
    return dict(
        shape_mae_m=float(np.mean(errors)), gradient_loss_m=float(np.mean(gradients))
    )


def geometry_loss(student, teacher, valid):
    error = centre(student, valid) - centre(teacher, valid)
    return (error.abs() * valid).sum() / valid.sum() + 2 * gradient_error(error, valid)


def pair_loss(student, teacher, valid):
    """Transfer broader depth differences, independent of vehicle distance."""
    error = student - teacher
    losses = []
    for step in (4, 8, 16):
        mh = valid[:, :, step:] * valid[:, :, :-step]
        mv = valid[:, step:, :] * valid[:, :-step, :]
        value = ((error[:, :, step:] - error[:, :, :-step]).abs() * mh).sum() + (
            (error[:, step:, :] - error[:, :-step, :]).abs() * mv
        ).sum()
        losses.append(value / (mh.sum() + mv.sum()).clamp_min(1))
    return torch.stack(losses).mean()


def train_student(
    kind, strength, seed, warm_start=False, initialize=None, augment=False
):
    if warm_start:
        initialize = "B"
    tag = f"student_{kind}_l{strength:g}_seed{seed}"
    tag += f"_init{initialize}" if initialize else ""
    tag += "_flip" if augment else ""
    folder = RUN / tag
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    train, val = GeometryData("train"), GeometryData("val")
    loader = DataLoader(train, batch_size=BATCH, shuffle=True)
    model = StudentNet().cuda()
    if initialize:
        _, state = load_teacher(initialize, seed)
        model.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    teacher_mode = "B" if kind.startswith("plain") else "D"
    teacher = (
        None
        if kind == "baseline"
        else np.load(
            RUN / f"teacher_{teacher_mode}_seed{seed}/shape_train.npy", mmap_mode="r"
        )
    )
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses, gt_losses, kd_losses = [], [], []
        for x, target, valid, indices in loader:
            x, target, valid = x.cuda(), target.cuda(), valid.cuda()
            reference = None
            if teacher is not None:
                reference = torch.from_numpy(np.array(teacher[indices.numpy()])).cuda()
            if augment:
                flipped = torch.rand(len(x), device=x.device) < 0.5
                x[flipped] = x[flipped].flip(-1)
                target[flipped] = target[flipped].flip(-1)
                valid[flipped] = valid[flipped].flip(-1)
                if reference is not None:
                    reference[flipped] = reference[flipped].flip(-1)
            prediction = model.shape_forward(x)
            gt = geometry_loss(prediction, target, valid)
            kd = torch.zeros((), device="cuda")
            if reference is not None:
                kd = geometry_loss(prediction, reference, valid)
                if kind.endswith(("structure", "selective")):
                    kd = kd + pair_loss(prediction, reference, valid)
                if kind.endswith("selective"):
                    # Use teacher geometry where its surface-difference target
                    # agrees with measured GT more closely than a flat surface.
                    error = centre(reference - target, valid).abs()
                    reliable = valid * (error < target.abs() + 0.05).float()
                    kd = geometry_loss(prediction, reference, reliable) + pair_loss(
                        prediction, reference, reliable
                    )
            loss = gt + strength * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            gt_losses.append(gt.item())
            kd_losses.append(kd.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                ground_truth_loss=float(np.mean(gt_losses)),
                distillation_loss=float(np.mean(kd_losses)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            torch.save(
                dict(
                    model=model.state_dict(),
                    kind=kind,
                    strength=strength,
                    seed=seed,
                    warm_start=warm_start,
                    initialize=initialize,
                    augment=augment,
                    epoch=epoch,
                    validation=metrics,
                ),
                folder / "best.pt",
            )
    return dict(
        tag=tag,
        kind=kind,
        strength=strength,
        seed=seed,
        warm_start=warm_start,
        initialize=initialize,
        augment=augment,
        best_validation_shape_mae_m=best,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["reproduce", "cache", "pilot", "warm-pilot", "mirror-pilot", "warm-mirror-pilot", "student"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument(
        "--kind",
        default="structure",
        choices=[
            "baseline",
            "plain",
            "angle",
            "structure",
            "selective",
            "plain_structure",
            "plain_selective",
        ],
    )
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--warm-start", action="store_true")
    parser.add_argument("--initialize", choices=["B", "D"])
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == "reproduce":
        protocol = dict(
            date="2026-11-25",
            objective="Transfer the repeated true-angle teacher advantage to students without angle inputs",
            teacher_architecture="Original GlobalShapeNet v2",
            teacher_epochs=EPOCHS,
            batch=BATCH,
            learning_rate=3e-4,
            seeds=args.seeds,
            training_scenes=["Scene01", "Scene02", "Scene06"],
            validation="Scene18",
            evaluation="Scene20",
            student_inference_inputs=["RGB", "coarse depth", "vehicle mask"],
            useful_gain=dict(
                student_vs_baseline_relative_mae_reduction=0.05,
                angle_teacher_vs_plain_teacher_distillation_relative_reduction=0.02,
                majority_of_three_seeds_improve=True,
            ),
            selection="Validation only; final comparisons use a frozen selected recipe",
            iteration_order=[
                "Replicate B vs true-angle D",
                "Output/shape-difference distillation",
                "Spatial relation or warm-start refinement driven by validation diagnostics",
            ],
            comparison_scope="Improvement or negative decision is for this operational vehicle-shape route",
        )
        write_json(RUN / "protocol.json", protocol)
        for seed in args.seeds:
            for mode in ["B", "D"]:
                reproduce_one(mode, seed)
    elif args.stage == "cache":
        result = {}
        for seed in args.seeds:
            result[str(seed)] = {
                mode: {
                    split: cache_teacher(mode, seed, split)
                    for split in ["train", "val", "test"]
                }
                for mode in ["B", "D"]
            }
        existing = RUN / "teacher_results.json"
        old = json.loads(existing.read_text()) if existing.exists() else {}
        old.update(result)
        write_json(existing, old)
    elif args.stage == "pilot":
        trials = []
        for kind, strength in [
            ("baseline", 0.0),
            ("plain", 0.5),
            ("angle", 0.5),
            ("structure", 0.5),
        ]:
            trials.append(train_student(kind, strength, 42))
        write_json(
            RUN / "pilot_selection.json",
            dict(
                trials=trials,
                selected=min(trials, key=lambda r: r["best_validation_shape_mae_m"]),
                selection="Scene18 validation only",
            ),
        )
    elif args.stage == "warm-pilot":
        trials = []
        for kind, strength, initialize in [
            ("baseline", 0.0, "B"),
            ("baseline", 0.0, "D"),
            ("plain", 0.5, "B"),
            ("angle", 0.5, "D"),
        ]:
            trials.append(train_student(kind, strength, 42, initialize=initialize))
        write_json(
            RUN / "warm_pilot_selection.json",
            dict(
                trials=trials,
                selected=min(trials, key=lambda r: r["best_validation_shape_mae_m"]),
                selection="Scene18 validation only; matched 15 teacher + 15 student epochs",
            ),
        )
    elif args.stage == "warm-mirror-pilot":
        trials = []
        for kind, strength, initialize in [("baseline", 0.0, "B"), ("plain_structure", 0.5, "B"), ("structure", 0.5, "D")]:
            trials.append(train_student(kind, strength, 42, initialize=initialize, augment=True))
        write_json(RUN / "warm_mirror_pilot_selection.json", dict(
            trials=trials,
            selected=min(trials, key=lambda r: r["best_validation_shape_mae_m"]),
            selection="Scene18 validation only; matched initialization budget and paired reflections",
        ))
    elif args.stage == "mirror-pilot":
        trials = []
        for kind, strength in [("baseline", 0.0), ("plain_structure", 0.5), ("structure", 0.5)]:
            trials.append(train_student(kind, strength, 42, augment=True))
        write_json(RUN / "mirror_pilot_selection.json", dict(
            trials=trials,
            selected=min(trials, key=lambda r: r["best_validation_shape_mae_m"]),
            selection="Scene18 validation only; identical paired reflections in all arms",
        ))
    else:
        for seed in args.seeds:
            train_student(
                args.kind,
                args.strength,
                seed,
                args.warm_start,
                args.initialize,
                args.augment,
            )


if __name__ == "__main__":
    main()
