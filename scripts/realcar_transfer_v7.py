"""Matched real-shape pretraining and mixed relative/metric adaptation."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler

from angle_distill_v5 import (
    StudentNet,
    GeometryData,
    geometry_loss,
    student_evaluate,
    seed_all,
    log,
    write_json,
    load_teacher,
    pair_loss,
)
from train_two_dataset_v3 import centre, per_mean
from train_feature_distill_v5 import capture, affinity_loss

RUN = Path("runs/realcar_transfer_v7")


class RealData(Dataset):
    def __init__(self, split, source="expanded", normalization="frame"):
        self.normalization = normalization
        self.source = source
        if source == "small":
            self.rows = [
                r
                for r in json.loads(
                    Path("runs/two_dataset_v3/realcar_rois.json").read_text()
                )
                if r["split"] == split
            ]
            self.samples = []
            for row in self.rows:
                with np.load(row["file"]) as f:
                    k = row["index"]
                    x = f[f"x{k}"].copy()
                    x[3] /= 80
                    self.samples.append(
                        (
                            np.concatenate(
                                (x, np.zeros((2, 128, 128), dtype="float32"))
                            ),
                            f[f"z{k}"].copy(),
                            f[f"v{k}"].astype("float32"),
                        )
                    )
                row["car"] = row["scene"]
        else:
            root = Path("data/realcar_v7")
            self.rows = [
                r
                for r in json.loads((root / "rows.json").read_text())
                if r["split"] == split
            ]
            self.x = np.load(root / f"{split}_x.npy", mmap_mode="r")
            self.z = np.load(root / f"{split}_z.npy", mmap_mode="r")
            self.v = np.load(root / f"{split}_valid.npy", mmap_mode="r")
        groups = defaultdict(list)
        self.spreads = []
        for i, row in enumerate(self.rows):
            if source == "small":
                z, v = self.samples[i][1:]
                spread = float(z[v > 0].std())
            else:
                spread = row["depth_std"]
            groups[row["car"]].append(i)
            self.spreads.append(spread)
        self.car_scale = {
            car: float(np.median([self.spreads[i] for i in ids]))
            for car, ids in groups.items()
        }
        self.groups = groups

    def __len__(self):
        return len(self.rows)

    def raw(self, index):
        arrays = (
            self.samples[index]
            if self.source == "small"
            else (self.x[index], self.z[index], self.v[index])
        )
        return tuple(torch.from_numpy(np.array(a, dtype="float32")) for a in arrays)

    def __getitem__(self, index):
        x, z, valid = self.raw(index)
        shape = centre(z, valid)
        scale = (
            self.spreads[index]
            if self.normalization == "frame"
            else self.car_scale[self.rows[index]["car"]]
        )
        return x, shape / max(scale, 0.02), valid, index


class PairData(Dataset):
    def __init__(self, base):
        self.base = base
        groups = defaultdict(list)
        for i, row in enumerate(base.rows):
            key = row["car"] if "car" in row else (row["scene"], row["track_id"])
            groups[key].append(i)
        self.partner = {
            index: ids[(j + max(1, len(ids) // 3)) % len(ids)]
            for ids in groups.values()
            for j, index in enumerate(ids)
        }

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        ids = (index, self.partner[index])
        samples = [
            self.base.raw(i) if isinstance(self.base, RealData) else self.base[i][:3]
            for i in ids
        ]
        return tuple(torch.stack([s[k] for s in samples]) for k in range(3))


class RoadRelativeData(Dataset):
    """Same relative targets from road crops for a matched pretraining control."""

    def __init__(self, normalization):
        self.base = GeometryData("train")
        self.normalization = normalization
        self.spreads = []
        groups = defaultdict(list)
        for i in range(len(self.base)):
            _, z, valid, _ = self.base[i]
            self.spreads.append(float(z[valid > 0].std(unbiased=False)))
            row = self.base.rows[i]
            groups[(row["scene"], row["track_id"])].append(i)
        self.scales = {}
        for ids in groups.values():
            scale = float(np.median([self.spreads[i] for i in ids]))
            self.scales.update({i: scale for i in ids})

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, z, valid, _ = self.base[index]
        scale = (
            self.spreads[index] if self.normalization == "frame" else self.scales[index]
        )
        return x, z / max(scale, 0.02), valid, index


def relative_loss(prediction, target, valid, pairwise=False):
    prediction, target = centre(prediction, valid), centre(target, valid)

    def normalize(value):
        spread = per_mean(value.square(), valid)
        if pairwise:
            spread = spread.reshape(-1, 2).mean(1).repeat_interleave(2)
        return value / spread.sqrt().clamp_min(0.02)[:, None, None]

    return geometry_loss(normalize(prediction), normalize(target), valid)


@torch.no_grad()
def real_score(model, data):
    errors = []
    model.eval()
    for x, target, valid, _ in DataLoader(data, batch_size=16):
        x, target, valid = x.cuda(), target.cuda(), valid.cuda()
        prediction = centre(model.shape_forward(x), valid)
        prediction /= (
            per_mean(prediction.square(), valid).sqrt().clamp_min(0.02)[:, None, None]
        )
        normalized = (
            target
            / per_mean(target.square(), valid).sqrt().clamp_min(0.02)[:, None, None]
        )
        errors.extend(per_mean((prediction - normalized).abs(), valid).tolist())
    return float(np.mean(errors))


def pretrain(seed, source="expanded", normalization="frame", epochs=12, control=False):
    folder = RUN / f"pretrain_{source}_{normalization}_seed{seed}"
    if control:
        folder = Path(str(folder) + "_vkitticontrol")
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    train, val = RealData("train", source, normalization), RealData(
        "val", source, normalization
    )
    sample_count = len(train)
    if control:
        train = RoadRelativeData(normalization)
    model = StudentNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    sampler = (
        RandomSampler(
            train,
            replacement=True,
            num_samples=sample_count,
            generator=torch.Generator().manual_seed(seed + 2000),
        )
        if control
        else None
    )
    loader = DataLoader(train, batch_size=16, shuffle=not control, sampler=sampler)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, target, valid, _ in loader:
            x, target, valid = x.cuda(), target.cuda(), valid.cuda()
            flipped = torch.rand(len(x), device="cuda") < 0.5
            x[flipped] = x[flipped].flip(-1)
            target[flipped] = target[flipped].flip(-1)
            valid[flipped] = valid[flipped].flip(-1)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=source == "expanded"
            ):
                prediction = model.shape_forward(x)
            prediction = prediction.float()
            loss = geometry_loss(prediction, target, valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        errors = []
        model.eval()
        with torch.no_grad():
            for x, target, valid, _ in DataLoader(val, batch_size=16):
                x, target, valid = x.cuda(), target.cuda(), valid.cuda()
                errors.extend(
                    per_mean(
                        (centre(model.shape_forward(x), valid) - target).abs(), valid
                    ).tolist()
                )
        score = float(np.mean(errors))
        log(
            folder,
            dict(
                epoch=epoch,
                train_loss=float(np.mean(losses)),
                validation_relative_shape_mae=score,
                source=source,
                normalization=normalization,
            ),
        )
        if score < best:
            best = score
            torch.save(
                dict(
                    model=model.state_dict(),
                    kind="relative_pretrain",
                    seed=seed,
                    epoch=epoch,
                    normalization=normalization,
                    source=source,
                    synthetic_control=control,
                    validation_relative_shape_mae=score,
                ),
                folder / "best.pt",
            )
    torch.save(
        dict(
            model=model.state_dict(),
            kind="relative_pretrain",
            seed=seed,
            epoch=epochs,
            normalization=normalization,
            source=source,
            synthetic_control=control,
            validation_relative_shape_mae=score,
        ),
        folder / "last.pt",
    )
    return folder


def adapt(
    seed,
    auxiliary="real",
    strength=0.1,
    source="expanded",
    pairwise=False,
    initial=None,
    epochs=15,
    distillation=None,
    learning_rate=3e-4,
    auxiliary_prior="raw",
    cosine=False,
):
    tag = f"adapt_{source}_{auxiliary}_l{strength:g}_{'pair' if pairwise else 'frame'}_seed{seed}"
    if initial:
        tag += f"_init{Path(initial).parent.name}"
    if distillation:
        tag += f"_kd{distillation}"
    if learning_rate != 3e-4:
        tag += f"_lr{learning_rate:g}"
    if auxiliary_prior != "raw":
        tag += f"_{auxiliary_prior}prior"
    if cosine:
        tag += "_cosine"
    folder = RUN / tag
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    train, val = GeometryData("train"), GeometryData("val")
    real = RealData("train", source)
    extra = PairData(real if auxiliary == "real" else train)
    loader = DataLoader(train, batch_size=16, shuffle=True)
    extra_loader = DataLoader(
        extra,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 1000),
    )
    model = StudentNet().cuda()
    path = (
        Path(initial)
        if initial
        else Path(f"runs/angle_distill_v5/teacher_B_seed{seed}/best.pt")
    )
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["model"]
    )
    if distillation:
        with torch.random.fork_rng(devices=[]):
            teacher, _ = load_teacher(distillation, seed)
        teacher.requires_grad_(False)
        student_features, teacher_features = capture(model), capture(teacher)
        alphas = torch.tensor(
            [float(r["alpha_rad"]) for r in train.rows], device="cuda"
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=learning_rate * 0.1
        )
        if cosine
        else None
    )
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        real_losses = []
        extra_iter = iter(extra_loader)
        for x, target, valid, indices in loader:
            try:
                ex, ez, ev = next(extra_iter)
            except StopIteration:
                extra_iter = iter(extra_loader)
                ex, ez, ev = next(extra_iter)
            ex, ez, ev = ex.flatten(0, 1), ez.flatten(0, 1), ev.flatten(0, 1)
            x, target, valid = x.cuda(), target.cuda(), valid.cuda()
            ex, ez, ev = ex.cuda(), ez.cuda(), ev.cuda()
            if auxiliary_prior == "zero":
                ex[:, 3] = 0
            if distillation:
                tx = x.clone()
                if distillation == "D":
                    angle = alphas[indices.cuda()]
                    tx[:, 5] = angle.cos()[:, None, None]
                    tx[:, 6] = angle.sin()[:, None, None]
                with torch.no_grad():
                    reference = teacher(tx, tx[:, 4]) + centre(tx[:, 3] * 80, tx[:, 4])
            inputs = torch.cat((x, ex))
            truth = torch.cat((target, ez))
            masks = torch.cat((valid, ev))
            flips = torch.rand(len(inputs), device="cuda") < 0.5
            inputs[flips] = inputs[flips].flip(-1)
            truth[flips] = truth[flips].flip(-1)
            masks[flips] = masks[flips].flip(-1)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=source == "expanded"
            ):
                prediction = model.shape_forward(inputs)
            prediction = prediction.float()
            metric = geometry_loss(
                prediction[: len(x)], truth[: len(x)], masks[: len(x)]
            )
            relative = relative_loss(
                prediction[len(x) :], truth[len(x) :], masks[len(x) :], pairwise
            )
            loss = metric + strength * relative
            if distillation:
                student_flips = flips[: len(x)]
                reference[student_flips] = reference[student_flips].flip(-1)
                aligned = {}
                for name, value in teacher_features.items():
                    aligned[name] = value.clone()
                    aligned[name][student_flips] = value[student_flips].flip(-1)
                kd = geometry_loss(prediction[: len(x)], reference, masks[: len(x)])
                kd += pair_loss(prediction[: len(x)], reference, masks[: len(x)])
                features = {
                    name: value[: len(x)].float()
                    for name, value in student_features.items()
                }
                hint = affinity_loss(features, aligned, inputs[: len(x), 4])
                loss += 0.1 * kd + 0.5 * hint
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            real_losses.append(relative.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                auxiliary_relative_loss=float(np.mean(real_losses)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            torch.save(
                dict(
                    model=model.state_dict(),
                    kind="realcar_transfer",
                    seed=seed,
                    epoch=epoch,
                    source=source,
                    auxiliary=auxiliary,
                    strength=strength,
                    pairwise=pairwise,
                    initial=str(path),
                    validation=metrics,
                    distillation=distillation,
                    training_precision="bf16" if source == "expanded" else "fp32",
                    learning_rate=learning_rate,
                    auxiliary_prior=auxiliary_prior,
                    cosine=cosine,
                ),
                folder / "best.pt",
            )
        if scheduler:
            scheduler.step()
    return dict(
        tag=tag,
        source=source,
        auxiliary=auxiliary,
        strength=strength,
        pairwise=pairwise,
        initial=str(path),
        seed=seed,
        distillation=distillation,
        learning_rate=learning_rate,
        auxiliary_prior=auxiliary_prior,
        cosine=cosine,
        best_validation_shape_mae_m=best,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pretrain", "adapt", "small-pilot"])
    parser.add_argument("--source", choices=["small", "expanded"], default="expanded")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalization", choices=["frame", "car"], default="frame")
    parser.add_argument("--auxiliary", choices=["real", "vkitti"], default="real")
    parser.add_argument("--strength", type=float, default=0.1)
    parser.add_argument("--pairwise", action="store_true")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--distillation", choices=["B", "D"])
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--auxiliary-prior", choices=["raw", "zero"], default="raw")
    parser.add_argument("--cosine", action="store_true")
    parser.add_argument("--pretrain-control", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    RUN.mkdir(exist_ok=True)
    if args.stage == "pretrain":
        pretrain(
            args.seed,
            args.source,
            args.normalization,
            args.epochs,
            args.pretrain_control,
        )
    elif args.stage == "small-pilot":
        trials = [
            adapt(42, aux, strength, "small", pairwise)
            for aux, strength, pairwise in [
                ("vkitti", 0.1, False),
                ("real", 0.1, False),
                ("real", 0.1, True),
            ]
        ]
        write_json(RUN / "small_pilot.json", trials)
    else:
        adapt(
            args.seed,
            args.auxiliary,
            args.strength,
            args.source,
            args.pairwise,
            args.initial,
            args.epochs,
            args.distillation,
            args.learning_rate,
            args.auxiliary_prior,
            args.cosine,
        )


if __name__ == "__main__":
    main()
