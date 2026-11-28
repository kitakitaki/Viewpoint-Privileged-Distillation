"""Share shape features while separating metric road and unitless real outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from angle_distill_v5 import (
    GeometryData,
    StudentNet,
    seed_all,
    student_evaluate,
    geometry_loss,
    log,
)
from realcar_transfer_v7 import RUN, RealData, RoadRelativeData


def train(seed, source="real", strength=0.05, epochs=12):
    if source == "none":
        strength = 0
    tag = f"relativehead_{source}_l{strength:g}_seed{seed}"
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
        shuffle=True,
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
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(relative_head.parameters()), lr=3e-5
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=3e-6
    )
    start = student_evaluate(model, val)["shape_mae_m"]
    best = start

    def save(epoch, metrics):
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
                learning_rate=3e-5,
                training_precision="fp32",
                auxiliary_target="centered scanner/track depth divided by per-vehicle median spread",
                deployment="relative head discarded; original metric model retained",
            ),
            folder / "best.pt",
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
            gt = geometry_loss(prediction[:n], truth, valid)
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
    return dict(
        tag=tag,
        source=source,
        seed=seed,
        strength=strength,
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
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = []
    for source in args.sources:
        results.append(train(args.seed, source, args.strength))
        (RUN / f"relative_head_pilot_seed{args.seed}.json").write_text(
            json.dumps(results, indent=2)
        )
