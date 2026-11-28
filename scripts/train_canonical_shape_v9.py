"""Train-only dense object coordinates for an angle-free depth student."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from angle_distill_v5 import (
    GeometryData,
    StudentNet,
    seed_all,
    load_teacher,
    geometry_loss,
    pair_loss,
    student_evaluate,
    log,
)
from train_feature_distill_v5 import capture, affinity_loss
from train_two_dataset_v3 import centre

RUN = Path("runs/canonical_shape_v9")
DATA = Path("data/canonical_shape_v9")


class CoordinateData(Dataset):
    def __init__(self, source):
        self.source = source
        if source == "real":
            metadata = json.loads(
                (RUN / "canonical_geometry.json").read_text(encoding="utf-8")
            )
            assert metadata["front_sign_verified"]
            self.indices = metadata["selected_indices"]["train"]
            self.x = np.load(
                Path(metadata["real_cache"]) / "train_x.npy", mmap_mode="r"
            )
            self.v = np.load(DATA / "real_train_valid.npy", mmap_mode="r")
            self.xyz = np.load(DATA / "real_train_coordinates.npy", mmap_mode="r")
        else:
            self.base = GeometryData("train")
            self.indices = list(range(len(self.base)))
            self.xyz = np.load(DATA / "road_train_coordinates.npy", mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        if self.source == "real":
            x = torch.from_numpy(np.array(self.x[i], dtype="float32"))
            valid = torch.from_numpy(np.array(self.v[i], dtype="float32"))
        else:
            x, _, valid, _ = self.base[i]
        target = torch.from_numpy(np.array(self.xyz[i], dtype="float32"))
        return x, target, valid, index


def coordinate_loss(prediction, target, valid):
    error = prediction - target
    point = (error.abs() * valid[:, None]).sum() / (3 * valid.sum()).clamp_min(1)
    h = valid[:, :, 1:] * valid[:, :, :-1]
    v = valid[:, 1:, :] * valid[:, :-1, :]
    gradient = ((error[:, :, :, 1:] - error[:, :, :, :-1]).abs() * h[:, None]).sum()
    gradient += ((error[:, :, 1:, :] - error[:, :, :-1, :]).abs() * v[:, None]).sum()
    gradient /= 3 * (h.sum() + v.sum()).clamp_min(1)
    return point + 2 * gradient


def projected_step(primary, auxiliary, parameters, strength):
    a = torch.autograd.grad(primary, parameters, retain_graph=True, allow_unused=True)
    b = torch.autograd.grad(auxiliary, parameters, allow_unused=True)
    shared = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    dot = sum((x * y).sum() for x, y in shared)
    norm = sum(x.square().sum() for x, y in shared).clamp_min(1e-12)
    norm_b = sum(y.square().sum() for x, y in shared).clamp_min(1e-12)
    coefficient = dot.clamp_max(0) / norm
    for parameter, x, y in zip(parameters, a, b):
        if x is None:
            parameter.grad = None if y is None else strength * y
        elif y is None:
            parameter.grad = x
        else:
            parameter.grad = x + strength * (y - coefficient * x)
    return float((dot / (norm * norm_b).sqrt()).item())


def train(seed, source, strength=0.1, epochs=15, project=False):
    tag = f"canonical_{source}_l{strength:g}_seed{seed}" + (
        "_projected" if project else ""
    )
    folder = RUN / tag
    folder.mkdir(exist_ok=True)
    shutil.copy2(__file__, folder / Path(__file__).name)
    seed_all(seed)
    data, val = GeometryData("train"), GeometryData("val")
    extra = CoordinateData("real" if source == "real" else "vkitti")
    loader = DataLoader(
        data,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 3000),
    )
    auxiliary_loader = DataLoader(
        extra,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 4000),
    )
    teacher, _ = load_teacher("D", seed)
    teacher.requires_grad_(False)
    model = StudentNet().cuda()
    initial = Path(f"runs/angle_distill_v5/teacher_B_seed{seed}/best.pt")
    model.load_state_dict(
        torch.load(initial, map_location="cpu", weights_only=False)["model"]
    )
    head = nn.Conv2d(24, 3, 1).cuda()
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    features = {}
    model.d0.register_forward_hook(
        lambda module, args, result: features.update(decoder=result)
    )
    teacher_features, student_features = capture(teacher), capture(model)
    alphas = torch.tensor([float(r["alpha_rad"]) for r in data.rows], device="cuda")
    parameters = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=3e-4)
    baseline = student_evaluate(model, val)
    best = baseline["shape_mae_m"]
    protocol = dict(
        seed=seed,
        source=source,
        coordinate_weight=strength,
        epochs=epochs,
        project_auxiliary_gradient=project,
        primary_batch=16,
        auxiliary_batch=8,
        auxiliary_images=len(extra),
        learning_rate=3e-4,
        geometry_distillation_weight=0.1,
        affinity_weight=0.5,
        coordinate_reference_length=4.5,
        angle_head=False,
        rays=False,
        inference="one five-input shape network; training coordinate head removed",
        selection="Scene18 depth shape only; existing v8 test conditions are reported diagnostics, not fresh confirmation",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (folder / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    def save(epoch, metrics, name="best.pt"):
        torch.save(
            dict(
                model=model.state_dict(),
                coordinate_head=head.state_dict(),
                kind="canonical_coordinate_auxiliary",
                epoch=epoch,
                validation=metrics,
                **protocol,
            ),
            folder / name,
        )

    save(0, baseline)
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        aux = iter(auxiliary_loader)
        losses, coordinates, cosines = [], [], []
        for batch, (x, truth, valid, indices) in enumerate(loader):
            try:
                ex, xyz, ev, _ = next(aux)
            except StopIteration:
                aux = iter(auxiliary_loader)
                ex, xyz, ev, _ = next(aux)
            x, truth, valid = x.cuda(), truth.cuda(), valid.cuda()
            ex, xyz, ev = ex.cuda(), xyz.cuda(), ev.cuda()
            n = len(x)
            inputs = torch.cat((x, ex))
            tx = x.clone()
            angle = alphas[indices.cuda()]
            tx[:, 5] = angle.cos()[:, None, None]
            tx[:, 6] = angle.sin()[:, None, None]
            flipped = torch.rand(len(inputs), device="cuda") < 0.5
            inputs[flipped] = inputs[flipped].flip(-1)
            truth[flipped[:n]] = truth[flipped[:n]].flip(-1)
            valid[flipped[:n]] = valid[flipped[:n]].flip(-1)
            xyz[flipped[n:]] = xyz[flipped[n:]].flip(-1)
            xyz[flipped[n:], 0] *= -1
            ev[flipped[n:]] = ev[flipped[n:]].flip(-1)
            with torch.no_grad():
                reference = teacher(tx, tx[:, 4]) + centre(tx[:, 3] * 80, tx[:, 4])
                reference[flipped[:n]] = reference[flipped[:n]].flip(-1)
                aligned = {
                    key: value.clone() for key, value in teacher_features.items()
                }
                for value in aligned.values():
                    value[flipped[:n]] = value[flipped[:n]].flip(-1)
            prediction = model.shape_forward(inputs)
            gt = geometry_loss(prediction[:n], truth, valid)
            kd = geometry_loss(prediction[:n], reference, valid) + pair_loss(
                prediction[:n], reference, valid
            )
            hint = affinity_loss(
                {k: v[:n] for k, v in student_features.items()}, aligned, inputs[:n, 4]
            )
            primary = gt + 0.1 * kd + 0.5 * hint
            auxiliary = (
                coordinate_loss(head(features["decoder"][n:]), xyz, ev)
                if source != "none"
                else primary.new_zeros(())
            )
            optimizer.zero_grad(set_to_none=True)
            if project and source != "none":
                cosines.append(projected_step(primary, auxiliary, parameters, strength))
            else:
                if source != "none" and epoch == 1 and batch < 8:
                    shared = list(model.middle.parameters())
                    a = torch.autograd.grad(primary, shared, retain_graph=True)
                    b = torch.autograd.grad(auxiliary, shared, retain_graph=True)
                    dot = sum((u * v).sum() for u, v in zip(a, b))
                    norm = sum(u.square().sum() for u in a) * sum(
                        v.square().sum() for v in b
                    )
                    cosines.append(float((dot / norm.sqrt().clamp_min(1e-12)).item()))
                (primary + strength * auxiliary).backward()
            optimizer.step()
            losses.append(primary.item())
            coordinates.append(auxiliary.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                primary_loss=float(np.mean(losses)),
                coordinate_loss=float(np.mean(coordinates)),
                gradient_cosine=float(np.mean(cosines)) if cosines else None,
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            save(epoch, metrics)
    save(epochs, metrics, "last.pt")
    return dict(
        tag=tag,
        source=source,
        seed=seed,
        projected=project,
        best_validation_shape_mae_m=best,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sources", nargs="+", default=["none", "real", "vkitti"])
    p.add_argument("--strength", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--project", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    results = []
    for source in args.sources:
        results.append(
            train(args.seed, source, args.strength, args.epochs, args.project)
        )
        (
            RUN / f"pilot_seed{args.seed}{'_projected' if args.project else ''}.json"
        ).write_text(json.dumps(results, indent=2), encoding="utf-8")
