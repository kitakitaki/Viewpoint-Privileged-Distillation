"""Matched teachers, angle-free students and real-shape adaptation on DA priors."""

import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import height_aligned_real_v11 as height
from angle_distill_v5 import GeometryData, geometry_loss, pair_loss, seed_all
from depth_anything_v14 import ROOT, DATA, read, write
from train_feature_distill_v5 import capture, affinity_loss
from train_mean_offset import MeanOffsetNet
from train_shape_refiner_v2 import GlobalShapeNet
from train_two_dataset_v3 import centre, per_mean

EPOCHS = 15


class MeanData(Dataset):
    def __init__(self, split):
        self.data = RoadData(split)
        target = DATA / "road" / f"{split}_mean.npy"
        if not target.exists():
            grouped = defaultdict(list)
            for i, row in enumerate(self.data.rows):
                grouped[(row["scene"], int(row["frame"]))].append(i)
            values = np.zeros(len(self.data), dtype="float32")
            for (scene, frame), indices in grouped.items():
                root = Path("data/vkitti2_selected") / scene / "clone/frames"
                truth = (
                    np.asarray(
                        Image.open(root / f"depth/Camera_0/depth_{frame:05d}.png"),
                        dtype="float32",
                    )
                    / 100
                )
                mask = np.asarray(
                    Image.open(
                        root
                        / f"instanceSegmentation/Camera_0/instancegt_{frame:05d}.png"
                    )
                )
                prior = np.load(DATA / "virtual_frames" / scene / f"{frame:05d}.npy")
                for i in indices:
                    inside = (
                        (mask == int(self.data.rows[i]["track_id"]) + 1)
                        & (truth > 0.1)
                        & (truth <= 80)
                    )
                    values[i] = (truth[inside] - prior[inside]).mean()
            np.save(target, values)
        self.target = np.load(target)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.data.x[i, :5])), torch.tensor(
            self.target[i]
        )


def train_mean():
    folder = ROOT / "strong_prior/shared_distance"
    if (folder / "complete.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(42)
    train, val = MeanData("train"), MeanData("val")
    model = MeanOffsetNet().cuda()
    nn.init.zeros_(model.output[-1].weight)
    nn.init.zeros_(model.output[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)

    @torch.no_grad()
    def score():
        model.eval()
        values = []
        for x, z in DataLoader(val, batch_size=32):
            values.extend((model(x.cuda()) - z.cuda()).abs().tolist())
        return float(np.mean(values))

    best = score()
    initial = best
    for epoch in range(0, EPOCHS + 1):
        if epoch:
            model.train()
            for x, z in DataLoader(train, batch_size=32, shuffle=True):
                loss = (model(x.cuda()) - z.cuda()).abs().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            value = score()
        else:
            value = best
        if epoch == 0 or value < best:
            best = value
            torch.save(
                dict(model=model.state_dict(), epoch=epoch, validation_mae_m=best),
                folder / "best.pt",
            )
        print("MEAN", epoch, value, best, flush=True)
    write(
        folder / "complete.json",
        dict(
            epochs=EPOCHS,
            initial_validation_mae_m=initial,
            best_validation_mae_m=best,
            shared_across_all_shape_arms=True,
            selection="Scene18 only; zero is epoch0 candidate",
        ),
    )


class RoadData(Dataset):
    def __init__(self, split="train", relative=False):
        self.base = (
            height.RoadData(split, relative) if relative else GeometryData(split)
        )
        self.rows = self.base.rows
        self.x = np.load(DATA / "road" / f"{split}_x.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        _, target, valid, _ = self.base[i]
        return torch.from_numpy(np.array(self.x[i])), target, valid, i


class RealData(Dataset):
    def __init__(self):
        root = DATA / "real"
        self.rows = read(root / "rows.json")
        self.x = np.load(root / "train_x.npy", mmap_mode="r")
        self.z = np.load(root / "train_z.npy", mmap_mode="r")
        self.v = np.load(root / "train_valid.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return (
            *(
                torch.from_numpy(np.array(a[i], dtype="float32"))
                for a in (self.x, self.z, self.v)
            ),
            i,
        )


class ResidualShapeNet(GlobalShapeNet):
    def shape_forward(self, x, angle=False):
        if not angle:
            x = x.clone()
            x[:, 5:] = 0
        m = x[:, 4]
        # GlobalShapeNet returns centered(raw)-centered(prior). Add twice the
        # prior to obtain centered(prior)+centered(raw); zero raw preserves D0.
        return super().forward(x, m) + 2 * centre(x[:, 3] * 80, m)


def model_path(kind, seed):
    return ROOT / "strong_prior" / f"{kind}_seed{seed}"


def load(kind, seed, deployed=False):
    state = torch.load(
        model_path(kind, seed) / "best.pt", map_location="cpu", weights_only=False
    )
    model = ResidualShapeNet()
    weights = dict(state["model"])
    if deployed:
        model.e0[0] = nn.Conv2d(5, 24, 3, padding=1)
        weights["e0.0.weight"] = weights["e0.0.weight"][:, :5].contiguous()
    model.load_state_dict(weights)
    return model.cuda().eval()


@torch.no_grad()
def evaluate(model, data, angle=False):
    model.eval()
    errors = []
    for x, z, v, _ in DataLoader(data, batch_size=16):
        x, z, v = x.cuda(), z.cuda(), v.cuda()
        if angle:
            raise ValueError("teacher angle validation uses evaluate_teacher")
        errors.extend(
            per_mean(
                (centre(model.shape_forward(x), v) - centre(z, v)).abs(), v
            ).tolist()
        )
    return float(np.mean(errors))


@torch.no_grad()
def evaluate_teacher(model, data, mode):
    model.eval()
    errors = []
    for x, z, v, indices in DataLoader(data, batch_size=16):
        x, z, v = x.cuda(), z.cuda(), v.cuda()
        if mode == "D":
            alpha = torch.tensor(
                [float(data.rows[i]["alpha_rad"]) for i in indices], device="cuda"
            )
            x[:, 5] = alpha.cos()[:, None, None]
            x[:, 6] = alpha.sin()[:, None, None]
        value = model.shape_forward(x, angle=True)
        errors.extend(per_mean((centre(value, v) - centre(z, v)).abs(), v).tolist())
    return float(np.mean(errors))


def train(kind, seed, *, output_root=None, auxiliary_data=None,
          teacher_mode=None, angle_supervision=True,
          prior_name="DA-V2 Metric Outdoor Base"):
    folder = (Path(output_root) / f"{kind}_seed{seed}"
              if output_root is not None else model_path(kind, seed))
    if (folder / "complete.json").exists():
        print("SKIP_COMPLETE", kind, seed, flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    data, val = RoadData(), RoadData("val")
    loader = DataLoader(
        data,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 3000),
    )
    is_teacher = kind.startswith("teacher")
    aux = kind.startswith("aux")
    teacher_mode = kind[-1] if is_teacher else teacher_mode
    model = ResidualShapeNet().cuda()
    if not is_teacher:
        state = torch.load(
            model_path("teacherB", seed) / "best.pt",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(state["model"])
    teacher_kind = "teacherB" if kind == "studentB" else "teacherD"
    if teacher_mode is not None:
        teacher_kind = "teacher" + teacher_mode
    distill = not is_teacher and kind != "direct"
    if distill:
        teacher = load(teacher_kind, seed)
        teacher.requires_grad_(False)
        tf, sf = capture(teacher), capture(model)
    extra_head = nn.Conv2d(24, 1, 1).cuda() if aux else None
    angle_head = nn.Linear(128, 2).cuda() if aux else None
    features = {}
    if aux:
        model.d0.register_forward_hook(
            lambda module, args, output: features.update(decoder=output)
        )
        extra_head.load_state_dict(model.output.state_dict())
        extra_data = (auxiliary_data if auxiliary_data is not None else
                      RealData() if kind == "aux_real" else RoadData(relative=True))
        extra_loader = DataLoader(
            extra_data,
            batch_size=8,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(seed + 4000),
        )
        extra_angles = torch.tensor(
            [float(r["alpha_rad"]) for r in extra_data.rows], device="cuda"
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    if aux:
        optimizer.add_param_group(
            dict(
                params=list(extra_head.parameters()) + list(angle_head.parameters()),
                lr=0.0001,
            )
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    angles = torch.tensor([float(r["alpha_rad"]) for r in data.rows], device="cuda")
    flip_rng = torch.Generator(device="cuda").manual_seed(seed + 5000)
    score = lambda: (
        evaluate_teacher(model, val, teacher_mode)
        if is_teacher
        else evaluate(model, val)
    )
    best = score()

    def save(epoch):
        torch.save(
            dict(
                model=model.state_dict(),
                kind=kind,
                seed=seed,
                epoch=epoch,
                validation_shape_mae_m=best,
                extra_head=extra_head.state_dict() if aux else None,
                angle_head=angle_head.state_dict() if aux else None,
                prior=prior_name,
                zero_residual_preserves_prior=True,
                parameterization="centered(prior)+centered(raw residual)",
                distillation_teacher=teacher_kind if distill else None,
                auxiliary_angle_supervision=angle_supervision,
            ),
            folder / "best.pt",
        )

    save(0)
    write(
        folder / "protocol.json",
        dict(
            kind=kind,
            seed=seed,
            epochs=EPOCHS,
            initial_validation=best,
            checkpoint_selection="Scene18 minimum including epoch0",
            depth_inputs="RGB,D0/80,mask; only teachers may read true angle",
            test_GT_alignment=False,
            distillation_teacher=teacher_kind if distill else None,
            auxiliary_angle_supervision=angle_supervision,
        ),
    )
    with (folder / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            iterator = iter(extra_loader) if aux else None
            losses = []
            for x, z, v, indices in loader:
                x, z, v = x.cuda(), z.cuda(), v.cuda()
                n = len(x)
                tx = x.clone()
                theta = angles[indices.cuda()]
                if is_teacher:
                    if teacher_mode == "D":
                        x[:, 5] = theta.cos()[:, None, None]
                        x[:, 6] = theta.sin()[:, None, None]
                    prediction = model.shape_forward(x, angle=True)
                    loss = geometry_loss(prediction, z, v)
                else:
                    if aux:
                        try:
                            ex, ez, ev, ei = next(iterator)
                        except StopIteration:
                            iterator = iter(extra_loader)
                            ex, ez, ev, ei = next(iterator)
                        ex, ez, ev = ex.cuda(), ez.cuda(), ev.cuda()
                        x = torch.cat((x, ex))
                    flipped = (
                        torch.rand(len(x), device="cuda", generator=flip_rng) < 0.5
                    )
                    x[flipped] = x[flipped].flip(-1)
                    z[flipped[:n]] = z[flipped[:n]].flip(-1)
                    v[flipped[:n]] = v[flipped[:n]].flip(-1)
                    if distill:
                        if teacher_kind == "teacherD":
                            tx[:, 5] = theta.cos()[:, None, None]
                            tx[:, 6] = theta.sin()[:, None, None]
                        with torch.no_grad():
                            reference = teacher.shape_forward(tx, angle=True)
                            reference[flipped[:n]] = reference[flipped[:n]].flip(-1)
                            aligned = {key: value.clone() for key, value in tf.items()}
                            for value in aligned.values():
                                value[flipped[:n]] = value[flipped[:n]].flip(-1)
                    prediction = model.shape_forward(x)
                    loss = geometry_loss(prediction[:n], z, v)
                    if distill:
                        kd = geometry_loss(prediction[:n], reference, v) + pair_loss(
                            prediction[:n], reference, v
                        )
                        hint = affinity_loss(
                            {key: value[:n] for key, value in sf.items()},
                            aligned,
                            x[:n, 4],
                        )
                        loss = loss + 0.1 * kd + 0.5 * hint
                    if aux:
                        ez[flipped[n:]] = ez[flipped[n:]].flip(-1)
                        ev[flipped[n:]] = ev[flipped[n:]].flip(-1)
                        if kind != "aux_none":
                            loss = loss + 0.1 * geometry_loss(
                                extra_head(features["decoder"][n:])[:, 0], ez, ev
                            )
                        mid = sf["middle"]
                        weight = F.interpolate(
                            x[:, 4:5], size=mid.shape[-2:], mode="area"
                        )
                        pooled = (mid * weight).sum((2, 3)) / weight.sum(
                            (2, 3)
                        ).clamp_min(1e-6)
                        vector = F.normalize(angle_head(pooled), dim=1)
                        angle = torch.cat((theta, extra_angles[ei.cuda()]))
                        direction = torch.stack((angle.cos(), angle.sin()), 1)
                        direction[flipped, 0] *= -1
                        error = 1 - (vector * direction).sum(1)
                        if angle_supervision:
                            loss = loss + 0.05 * error[:n].mean()
                            if kind != "aux_none":
                                loss = loss + 0.05 * error[n:].mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            value = score()
            if value < best:
                best = value
                save(epoch)
            log = dict(
                kind=kind,
                seed=seed,
                epoch=epoch,
                loss=float(np.mean(losses)),
                validation_shape_mae_m=value,
                best_validation_shape_mae_m=best,
            )
            history.write(__import__("json").dumps(log) + "\n")
            history.flush()
            print("TRAIN", log, flush=True)
            scheduler.step()
    write(
        folder / "complete.json",
        dict(kind=kind, seed=seed, epochs=EPOCHS, best_validation_shape_mae_m=best),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    parser.add_argument(
        "--kinds",
        nargs="+",
        default=[
            "teacherB",
            "teacherD",
            "direct",
            "studentB",
            "studentD",
            "aux_none",
            "aux_vkitti",
            "aux_real",
        ],
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = Path(__file__)
    snapshot = ROOT / "frozen_sources"
    snapshot.mkdir(exist_ok=True)
    shutil.copy2(source, snapshot / source.name)
    protocol = read(ROOT / "protocol.json")
    protocol["training_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    write(ROOT / "protocol.json", protocol)
    height.RUN = ROOT / "controls_setup"
    height.prepare()
    train_mean()
    for seed in args.seeds:
        for kind in args.kinds:
            train(kind, seed)
    print("STRONG_PRIOR_TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
