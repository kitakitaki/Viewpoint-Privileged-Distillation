"""Replay unitless shape features while retaining the strong metric road student."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from angle_distill_v5 import (
    GeometryData,
    StudentNet,
    seed_all,
    student_evaluate,
    geometry_loss,
    log,
)
from train_shape_refiner_v2 import GlobalShapeNet
from train_feature_distill_v5 import capture, affinity_loss
from realcar_transfer_v7 import RUN, RealData


class FeatureImages(Dataset):
    def __init__(self, source):
        self.real = source == "real"
        self.base = RealData("train") if self.real else GeometryData("train")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, _, valid = self.base.raw(index) if self.real else self.base[index][:3]
        return x, valid


def train(seed, source="real", strength=0.05, centered=True, epochs=12):
    if source == "none":
        strength = 0
    tag = f"featurereplay_{source}_b{strength:g}_{'center' if centered else 'raw'}_seed{seed}"
    folder = RUN / tag
    folder.mkdir(exist_ok=True)
    seed_all(seed)
    data, val = GeometryData("train"), GeometryData("val")
    loader = DataLoader(
        data,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 3000),
    )
    extra_loader = DataLoader(
        FeatureImages(source),
        batch_size=8,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 4000),
    )
    teacher_path = None
    if source != "none":
        suffix = "_vkitticontrol" if source == "vkitti" else ""
        teacher_path = RUN / f"pretrain_expanded_car_seed{seed}{suffix}/last.pt"
        teacher = GlobalShapeNet().cuda().eval().requires_grad_(False)
        teacher.load_state_dict(
            torch.load(teacher_path, map_location="cpu", weights_only=False)["model"]
        )
        teacher_features = capture(teacher)
    model = StudentNet().cuda()
    initial = Path(
        f"runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt"
    )
    model.load_state_dict(
        torch.load(initial, map_location="cpu", weights_only=False)["model"]
    )
    student_features = capture(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=3e-6
    )
    start = student_evaluate(model, val)["shape_mae_m"]
    best = start

    def save(epoch, metrics):
        torch.save(
            dict(
                model=model.state_dict(),
                kind="geometry_feature_replay",
                seed=seed,
                epoch=epoch,
                source=source,
                strength=strength,
                centered=centered,
                teacher=str(teacher_path) if teacher_path else None,
                initial=str(initial),
                validation=metrics,
                learning_rate=3e-5,
                training_precision="fp32",
                real_depth_used_in_student_output_loss=False,
            ),
            folder / "best.pt",
        )

    save(0, dict(shape_mae_m=start))
    for epoch in range(1, epochs + 1):
        model.train()
        extra_iter = iter(extra_loader)
        losses, hints = [], []
        for x, truth, valid, _ in loader:
            try:
                ex, ev = next(extra_iter)
            except StopIteration:
                extra_iter = iter(extra_loader)
                ex, ev = next(extra_iter)
            x, truth, valid = x.cuda(), truth.cuda(), valid.cuda()
            ex, ev = ex.cuda(), ev.cuda()
            n = len(x)
            inputs = torch.cat((x, ex))
            flips = torch.rand(len(inputs), device="cuda") < 0.5
            if source != "none":
                with torch.no_grad():
                    teacher(ex, ex[:, 4])
                    aligned = {}
                    for name, feature in teacher_features.items():
                        aligned[name] = feature.clone()
                        aligned[name][flips[n:]] = feature[flips[n:]].flip(-1)
            inputs[flips] = inputs[flips].flip(-1)
            truth[flips[:n]] = truth[flips[:n]].flip(-1)
            valid[flips[:n]] = valid[flips[:n]].flip(-1)
            ev[flips[n:]] = ev[flips[n:]].flip(-1)
            prediction = model.shape_forward(inputs)
            gt = geometry_loss(prediction[:n], truth, valid)
            if source != "none":
                feature = {name: value[n:] for name, value in student_features.items()}
                hint = affinity_loss(feature, aligned, ev, centered)
            else:
                hint = gt.new_zeros(())
            loss = gt + strength * hint
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            hints.append(hint.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                feature_loss=float(np.mean(hints)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            save(epoch, metrics)
        scheduler.step()
    return dict(
        tag=tag,
        source=source,
        seed=seed,
        strength=strength,
        centered=centered,
        initial_validation_shape_mae_m=start,
        best_validation_shape_mae_m=best,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["real", "vkitti", "none"],
        default=["none", "real", "vkitti"],
    )
    parser.add_argument("--strength", type=float, default=0.05)
    parser.add_argument(
        "--centered", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = []
    for source in args.sources:
        results.append(train(args.seed, source, args.strength, args.centered))
        (RUN / f"geometry_feature_pilot_seed{args.seed}.json").write_text(
            json.dumps(results, indent=2)
        )
