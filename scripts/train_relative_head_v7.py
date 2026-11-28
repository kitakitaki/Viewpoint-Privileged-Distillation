"""Share shape features while separating metric road and unitless real outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from angle_distill_v5 import (
    GeometryData,
    StudentNet,
    seed_all,
    student_evaluate,
    geometry_loss,
    log,
)
from realcar_transfer_v7 import RUN, RealData, RoadRelativeData
from train_two_dataset_v3 import centre, per_mean


def observation_loss(prediction, target, valid):
    error = centre(prediction - target, valid)
    pixel = per_mean(error.abs(), valid)
    h = valid[:, :, 1:] * valid[:, :, :-1]
    v = valid[:, 1:, :] * valid[:, :-1, :]
    difference = ((error[:, :, 1:] - error[:, :, :-1]).abs() * h).sum((1, 2))
    difference += ((error[:, 1:, :] - error[:, :-1, :]).abs() * v).sum((1, 2))
    gradient = difference / (h.sum((1, 2)) + v.sum((1, 2))).clamp_min(1)
    return (pixel + 2 * gradient).mean()


def angle_sampler(road, seed):
    angles = np.array([float(r["alpha_rad"]) for r in road.rows])
    bins = np.floor((angles + np.pi + np.pi / 16) / (2 * np.pi / 16)).astype(int) % 16
    good = road.base.valid.reshape(len(road), -1).sum(1) > 0
    counts = np.bincount(bins[good], minlength=16)
    mirror = (8 - bins) % 16
    weights = good / np.maximum(counts[bins] + counts[mirror], 1)
    return WeightedRandomSampler(
        torch.from_numpy(weights),
        len(road),
        replacement=True,
        generator=torch.Generator().manual_seed(seed + 9000),
    )


def train(seed, source="real", strength=0.05, epochs=12, balanced=False):
    if source == "none":
        strength = 0
    tag = f"relativehead_{source}_l{strength:g}_seed{seed}"
    if balanced:
        tag += "_balanced"
    folder = RUN / tag
    folder.mkdir(exist_ok=True)
    seed_all(seed)
    road, val = GeometryData("train"), GeometryData("val")
    auxiliary = (
        RealData("train", normalization="car")
        if source == "real"
        else RoadRelativeData("car")
    )
    loader = DataLoader(
        road,
        batch_size=16,
        shuffle=not balanced,
        sampler=angle_sampler(road, seed) if balanced else None,
        generator=torch.Generator().manual_seed(seed + 3000),
    )
    auxiliary_loader = DataLoader(
        auxiliary,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 4000),
    )
    model = StudentNet().cuda()
    initial = Path(
        f"runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt"
    )
    model.load_state_dict(
        torch.load(initial, weights_only=False, map_location="cpu")["model"]
    )
    with torch.random.fork_rng(devices=[]):
        relative_head = nn.Conv2d(24, 1, 1).cuda()
    with torch.no_grad():
        relative_head.weight.copy_(model.output.weight * 2)
        relative_head.bias.copy_(model.output.bias * 2)
    features = {}
    model.d0.register_forward_hook(
        lambda module, args, result: features.update(decoder=result)
    )
    rate = 1e-4 if balanced else 3e-5
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(relative_head.parameters()), lr=rate
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=rate * 0.1
    )
    start = student_evaluate(model, val)["shape_mae_m"]
    best = start

    def save(epoch, metrics, filename="best.pt"):
        torch.save(
            dict(
                model=model.state_dict(),
                relative_head=relative_head.state_dict(),
                kind="relative_shape_auxiliary_head",
                seed=seed,
                epoch=epoch,
                source=source,
                strength=strength,
                initial=str(initial),
                validation=metrics,
                learning_rate=rate,
                primary_view_balanced=balanced,
                primary_loss="observation_equal" if balanced else "pixel_weighted",
                training_precision="fp32",
                auxiliary_target="centered scanner/track depth divided by per-vehicle median spread",
                deployment="relative head discarded; original metric model retained",
            ),
            folder / filename,
        )

    save(0, dict(shape_mae_m=start))
    for epoch in range(1, epochs + 1):
        model.train()
        relative_head.train()
        extra = iter(auxiliary_loader)
        losses, relative_losses = [], []
        for x, truth, valid, _ in loader:
            try:
                ex, ez, ev, _ = next(extra)
            except StopIteration:
                extra = iter(auxiliary_loader)
                ex, ez, ev, _ = next(extra)
            x, truth, valid = x.cuda(), truth.cuda(), valid.cuda()
            ex, ez, ev = ex.cuda(), ez.cuda(), ev.cuda()
            n = len(x)
            inputs = torch.cat((x, ex))
            flips = torch.rand(len(inputs), device="cuda") < 0.5
            inputs[flips] = inputs[flips].flip(-1)
            truth[flips[:n]] = truth[flips[:n]].flip(-1)
            valid[flips[:n]] = valid[flips[:n]].flip(-1)
            ez[flips[n:]] = ez[flips[n:]].flip(-1)
            ev[flips[n:]] = ev[flips[n:]].flip(-1)
            prediction = model.shape_forward(inputs)
            gt = (observation_loss if balanced else geometry_loss)(
                prediction[:n], truth, valid
            )
            if source != "none":
                relative_shape = relative_head(features["decoder"][n:])[:, 0]
                relative = geometry_loss(relative_shape, ez, ev)
            else:
                relative = gt.new_zeros(())
            loss = gt + strength * relative
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            relative_losses.append(relative.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                auxiliary_shape_loss=float(np.mean(relative_losses)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            save(epoch, metrics)
        scheduler.step()
    save(epochs, metrics, "last.pt")
    return dict(
        tag=tag,
        source=source,
        seed=seed,
        strength=strength,
        balanced=balanced,
        initial_validation_shape_mae_m=start,
        best_validation_shape_mae_m=best,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["none", "real", "vkitti"],
        default=["none", "real", "vkitti"],
    )
    parser.add_argument("--strength", type=float, default=0.05)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = []
    for source in args.sources:
        results.append(train(args.seed, source, args.strength, balanced=args.balanced))
        family = "balanced_head" if args.balanced else "relative_head"
        (RUN / f"{family}_pilot_seed{args.seed}.json").write_text(
            json.dumps(results, indent=2)
        )
