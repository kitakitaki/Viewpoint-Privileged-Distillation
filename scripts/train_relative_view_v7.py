"""Train-only relative viewing angles from real camera orbits, with shape replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from angle_distill_v5 import (
    GeometryData,
    StudentNet,
    geometry_loss,
    seed_all,
    log,
    student_evaluate,
)
from realcar_transfer_v7 import RealData, PairData, RUN
from train_feature_distill_v5 import capture
from train_two_dataset_v3 import centre, per_mean


class ViewPairs(PairData):
    def __init__(self, data):
        super().__init__(data)
        if isinstance(data, RealData):
            orbit = {
                (r["car"], r["frame"]): r["orbit_rad"]
                for r in json.loads((RUN / "relative_orbit_labels.json").read_text())
            }
            # KITTI alpha increases opposite to atan2(world Z, world X).
            self.angles = [-orbit[(r["car"], r["frame"])] for r in data.rows]
        else:
            self.angles = [float(r["alpha_rad"]) for r in data.rows]

    def __getitem__(self, index):
        samples = super().__getitem__(index)
        return (
            *samples,
            torch.tensor([self.angles[index], self.angles[self.partner[index]]]),
        )


def pooled_view(features, mask, head):
    feature = features["middle"].float()
    weight = F.interpolate(mask[:, None], size=feature.shape[-2:], mode="area")
    vector = (feature * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-6)
    return F.normalize(head(vector), dim=1)


def canonical_shape_loss(prediction, target, valid, scale=0.5):
    """Normalize measured view pairs only; retain stable metric-output gradients."""
    target = centre(target, valid)
    variance = per_mean(target.square(), valid).reshape(-1, 2).mean(1)
    spread = variance.sqrt().clamp_min(0.02).repeat_interleave(2)
    target = scale * target / spread[:, None, None]
    return geometry_loss(prediction, target, valid)


def task_gradients(primary, auxiliary, parameters, keep_graph=False):
    a = torch.autograd.grad(primary, parameters, retain_graph=True)
    b = torch.autograd.grad(auxiliary, parameters, retain_graph=keep_graph)
    dot = sum((x * y).sum() for x, y in zip(a, b))
    norm_a = sum(x.square().sum() for x in a)
    norm_b = sum(y.square().sum() for y in b)
    cosine = dot / (norm_a * norm_b).sqrt().clamp_min(1e-12)
    return a, b, dot, norm_a, cosine.item()


def train(
    seed,
    auxiliary="real",
    view_strength=0.05,
    epochs=12,
    initial_kind="angle",
    project_aux=False,
):
    tag = f"relativeview_{auxiliary}_v{view_strength:g}_seed{seed}_init{initial_kind}"
    if project_aux:
        tag += "_projected"
    folder = RUN / tag
    folder.mkdir(exist_ok=True)
    seed_all(seed)
    road, val = GeometryData("train"), GeometryData("val")
    extra = ViewPairs(RealData("train") if auxiliary == "real" else road)
    main_loader = DataLoader(road, batch_size=16, shuffle=True)
    extra_loader = DataLoader(
        extra,
        batch_size=4,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 1000),
    )
    model = StudentNet().cuda()
    initial = (
        Path("runs/angle_distill_v5")
        / (
            f"student_baseline_l0_seed{seed}_initB_flip"
            if initial_kind == "direct"
            else f"student_warpD_f0.5_l0.1_seed{seed}_initB_flip"
        )
        / "best.pt"
    )
    model.load_state_dict(
        torch.load(initial, map_location="cpu", weights_only=False)["model"]
    )
    with torch.random.fork_rng(devices=[]):
        head = nn.Linear(128, 2).cuda()
    features = capture(model)
    alphas = torch.tensor([float(r["alpha_rad"]) for r in road.rows], device="cuda")
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()), lr=5e-5
    )
    parameters = list(model.parameters()) + list(head.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=5e-6
    )
    best = student_evaluate(model, val)["shape_mae_m"]

    def save(epoch, metrics):
        torch.save(
            dict(
                model=model.state_dict(),
                view_head=head.state_dict(),
                kind="relative_view",
                seed=seed,
                epoch=epoch,
                auxiliary=auxiliary,
                view_strength=view_strength,
                validation=metrics,
                initial=str(initial),
                canonical_shape_scale_m=0.5,
                canonical_shape_weight=0.1,
                learning_rate=5e-5,
                initial_kind=initial_kind,
                training_precision="bf16",
                project_auxiliary_gradient=project_aux,
            ),
            folder / "best.pt",
        )

    save(0, dict(shape_mae_m=best))
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        extra_iter = iter(extra_loader)
        losses, view_losses = [], []
        cosines = []
        for batch, (x, target, valid, indices) in enumerate(main_loader):
            try:
                ex, ez, ev, angle = next(extra_iter)
            except StopIteration:
                extra_iter = iter(extra_loader)
                ex, ez, ev, angle = next(extra_iter)
            n = len(x)
            inputs = torch.cat((x, ex.flatten(0, 1))).cuda()
            truth = torch.cat((target, ez.flatten(0, 1))).cuda()
            masks = torch.cat((valid, ev.flatten(0, 1))).cuda()
            flips = torch.rand(len(inputs), device="cuda") < 0.5
            inputs[flips] = inputs[flips].flip(-1)
            truth[flips] = truth[flips].flip(-1)
            masks[flips] = masks[flips].flip(-1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model.shape_forward(inputs)
            prediction = prediction.float()
            depth = geometry_loss(prediction[:n], truth[:n], masks[:n])
            extra_depth = 0.1 * canonical_shape_loss(
                prediction[n:], truth[n:], masks[n:]
            )
            vector = pooled_view(features, inputs[:, 4], head)
            # Bring both single-image outputs back to their original view coordinates.
            vector = torch.stack(
                (torch.where(flips, -vector[:, 0], vector[:, 0]), vector[:, 1]), 1
            )
            alpha = alphas[indices.cuda()]
            target_angle = torch.stack((alpha.cos(), alpha.sin()), 1)
            absolute = (1 - (vector[:n] * target_angle).sum(1)).mean()
            a, b = vector[n:].reshape(-1, 2, 2).unbind(1)
            delta = (angle[:, 1] - angle[:, 0]).cuda()
            rotated = torch.stack(
                (
                    a[:, 0] * delta.cos() - a[:, 1] * delta.sin(),
                    a[:, 0] * delta.sin() + a[:, 1] * delta.cos(),
                ),
                1,
            )
            relative = (1 - (rotated * b).sum(1)).mean()
            view = absolute + relative
            primary = depth + view_strength * absolute
            auxiliary_loss = extra_depth + view_strength * relative
            loss = primary + auxiliary_loss
            optimizer.zero_grad(set_to_none=True)
            if project_aux:
                ga, gb, dot, norm, cosine = task_gradients(
                    primary, auxiliary_loss, parameters
                )
                coefficient = (dot / norm.clamp_min(1e-12)).clamp_max(0)
                for parameter, a, b in zip(parameters, ga, gb):
                    parameter.grad = a + b - coefficient * a
                cosines.append(cosine)
            else:
                if epoch == 1 and batch < 8:
                    *_, cosine = task_gradients(
                        primary, auxiliary_loss, parameters, keep_graph=True
                    )
                    cosines.append(cosine)
                loss.backward()
            optimizer.step()
            losses.append(loss.item())
            view_losses.append(view.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                view_loss=float(np.mean(view_losses)),
                sampled_task_gradient_cosine=(
                    float(np.mean(cosines)) if cosines else None
                ),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            save(epoch, metrics)
        scheduler.step()
    return dict(
        tag=tag,
        seed=seed,
        auxiliary=auxiliary,
        view_strength=view_strength,
        project_aux=project_aux,
        best_validation_shape_mae_m=best,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auxiliary", choices=["real", "vkitti"], default="real")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--view-strength", type=float, default=0.05)
    parser.add_argument("--initial-kind", choices=["direct", "angle"], default="angle")
    parser.add_argument("--project-aux", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(
        args.seed,
        args.auxiliary,
        args.view_strength,
        initial_kind=args.initial_kind,
        project_aux=args.project_aux,
    )
