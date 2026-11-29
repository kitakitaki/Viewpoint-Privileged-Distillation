"""Transfer angle-conditioned spatial features to a five-input student path."""

import argparse
import json

import torch
import numpy as np
from torch.nn import functional as F
from torch import nn
from torch.utils.data import DataLoader

from angle_distill_v5 import (
    RUN,
    BATCH,
    EPOCHS,
    GeometryData,
    StudentNet,
    seed_all,
    load_teacher,
    geometry_loss,
    pair_loss,
    student_evaluate,
    log,
    write_json,
)
from train_two_dataset_v3 import centre


def capture(model):
    features = {}
    for name in ("middle", "d3"):
        getattr(model, name).register_forward_hook(
            lambda module, inputs, output, key=name: features.__setitem__(key, output)
        )
    return features


def feature_loss(student, teacher, mask, adapters):
    losses = []
    for name in student:
        a, b = adapters[name](student[name]), teacher[name]
        weight = F.interpolate(mask[:, None], size=a.shape[-2:], mode="area")[:, 0]
        difference = 1 - (F.normalize(a, dim=1) * F.normalize(b, dim=1)).sum(1)
        losses.append((difference * weight).sum() / weight.sum().clamp_min(1))
    return torch.stack(losses).mean()


def affinity_loss(student, teacher, mask, centered=False):
    """Match spatial relations without requiring identical feature channels."""
    losses = []
    for name in student:
        a, b = student[name], teacher[name]
        weight = F.interpolate(mask[:, None], size=a.shape[-2:], mode="area").flatten(2)
        pair_weight = weight.transpose(1, 2) * weight
        a, b = a.flatten(2), b.flatten(2)
        if centered:
            a = a - (a * weight).sum(2, keepdim=True) / weight.sum(
                2, keepdim=True
            ).clamp_min(1e-6)
            b = b - (b * weight).sum(2, keepdim=True) / weight.sum(
                2, keepdim=True
            ).clamp_min(1e-6)
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)
        difference = (a.transpose(1, 2) @ a - b.transpose(1, 2) @ b).abs()
        losses.append((difference * pair_weight).sum() / pair_weight.sum().clamp_min(1))
    return torch.stack(losses).mean()


def train(
    mode,
    seed,
    feature_strength=0.1,
    strength=0.5,
    initialize="B",
    warped=False,
    centered=False,
    output_root=None,
    teacher_root=None,
):
    family = "center" if centered else ("warp" if warped else "online")
    tag = f"student_{family}{mode}_f{feature_strength:g}_l{strength:g}_seed{seed}_init{initialize}_flip"
    folder = (output_root or RUN) / tag
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    data, val = GeometryData("train"), GeometryData("val")
    loader = DataLoader(data, batch_size=BATCH, shuffle=True)
    teacher, _ = load_teacher(mode, seed, root=teacher_root)
    teacher.requires_grad_(False)
    model = StudentNet().cuda()
    initial = torch.load(
        (teacher_root or RUN) / f"teacher_{initialize}_seed{seed}/best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(initial["model"])
    # Adapters align feature channels during training and are discarded at export.
    # Keep the data-order RNG identical to the matched continuation baseline.
    with torch.random.fork_rng(devices=[]):
        adapters = nn.ModuleDict(
            {
                name: nn.Conv2d(channels, channels, 1, bias=False)
                for name, channels in (("middle", 128), ("d3", 96))
            }
        )
        for layer in adapters.values():
            nn.init.dirac_(layer.weight)
    adapters = adapters.cuda()
    student_features, teacher_features = capture(model), capture(teacher)
    alphas = torch.tensor([float(r["alpha_rad"]) for r in data.rows], device="cuda")
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(adapters.parameters()), lr=3e-4
    )
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses, geometric, hints = [], [], []
        for x, target, valid, indices in loader:
            x, target, valid = x.cuda(), target.cuda(), valid.cuda()
            flipped = torch.rand(len(x), device="cuda") < 0.5
            original = x.clone() if warped else None
            x[flipped] = x[flipped].flip(-1)
            target[flipped] = target[flipped].flip(-1)
            valid[flipped] = valid[flipped].flip(-1)
            tx = original if warped else x.clone()
            if mode == "D":
                angle = alphas[indices.cuda()]
                cosine, sine = angle.cos(), angle.sin()
                # KITTI yaw=0 points along camera +X. Reflection maps
                # alpha to pi-alpha: cosine changes sign, sine is unchanged.
                if not warped:
                    cosine[flipped] *= -1
                tx[:, 5] = cosine[:, None, None]
                tx[:, 6] = sine[:, None, None]
            with torch.no_grad():
                reference = teacher(tx, tx[:, 4]) + centre(tx[:, 3] * 80, tx[:, 4])
                aligned = {}
                if warped:
                    reference[flipped] = reference[flipped].flip(-1)
                    for name, value in teacher_features.items():
                        aligned[name] = value.clone()
                        aligned[name][flipped] = value[flipped].flip(-1)
            prediction = model.shape_forward(x)
            gt = geometry_loss(prediction, target, valid)
            kd = geometry_loss(prediction, reference, valid) + pair_loss(
                prediction, reference, valid
            )
            hint = (
                affinity_loss(student_features, aligned, x[:, 4], centered=centered)
                if warped
                else feature_loss(student_features, teacher_features, x[:, 4], adapters)
            )
            loss = gt + strength * kd + feature_strength * hint
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            geometric.append(kd.item())
            hints.append(hint.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                distillation_loss=float(np.mean(geometric)),
                feature_loss=float(np.mean(hints)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            torch.save(
                dict(
                    model=model.state_dict(),
                    feature_adapters=adapters.state_dict(),
                    kind=(
                        "centered_affinity"
                        if centered
                        else ("warped_affinity" if warped else "online_feature")
                    ),
                    teacher_mode=mode,
                    feature_strength=feature_strength,
                    strength=strength,
                    seed=seed,
                    initialize=initialize,
                    augment=True,
                    epoch=epoch,
                    validation=metrics,
                    teacher_root=str(teacher_root or RUN),
                ),
                folder / "best.pt",
            )
    return dict(
        tag=tag,
        mode=mode,
        seed=seed,
        initialize=initialize,
        warped=warped,
        centered=centered,
        feature_strength=feature_strength,
        strength=strength,
        best_validation_shape_mae_m=best,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", choices=["B", "D"], default=["B", "D"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--feature-strength", type=float, default=0.1)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--initialize", choices=["B", "D"], default="B")
    parser.add_argument("--warped-affinity", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    trials = []
    for seed in args.seeds:
        for mode in args.modes:
            trials.append(
                train(
                    mode,
                    seed,
                    args.feature_strength,
                    args.strength,
                    args.initialize,
                    args.warped_affinity,
                )
            )
    name = f"feature_trials_f{args.feature_strength:g}_l{args.strength:g}_seeds{'_'.join(map(str,args.seeds))}.json"
    write_json(RUN / name, trials)


if __name__ == "__main__":
    main()
