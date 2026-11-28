"""Train-only observation-angle supervision for vehicle depth shape.

All methods share depth architecture and 3DRealCar initialization. B uses depth
loss only, G supervises a pooled encoder feature, S supervises spatial decoder
features. No angle is passed to the depth path at training or inference.
"""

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
from torch.utils.data import Dataset, DataLoader

from train_shape_refiner_v2 import ConvBlock
from train_two_dataset_v3 import centre, common, per_mean

RUN = Path("runs/aux_angle_v4")
EPOCHS = 18
BATCH = 24


class VehicleData(Dataset):
    """Recover GT centered shape from the existing centered-residual cache."""

    def __init__(self, split):
        with Path("data/manifests/vehicles.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            self.rows = [r for r in csv.DictReader(f) if r["split"] == split]
        root = Path("data/vehicle_rois")
        self.inputs = np.load(root / f"{split}_inputs.npy", mmap_mode="r")
        self.targets = np.load(root / f"{split}_target.npy", mmap_mode="r")
        self.valid = np.load(root / f"{split}_valid.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        x = torch.from_numpy(np.array(self.inputs[index]))
        x[3] *= 80
        valid = torch.from_numpy(np.array(self.valid[index], dtype="float32"))
        residual = torch.from_numpy(np.array(self.targets[index]))
        target = centre(residual + x[3], valid)
        alpha = float(self.rows[index]["alpha_rad"])
        return x, target, valid, torch.tensor([math.cos(alpha), math.sin(alpha)]), index


class AuxShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0 = ConvBlock(7, 16)
        self.e1 = ConvBlock(16, 32)
        self.e2 = ConvBlock(32, 64)
        self.mid = ConvBlock(64, 96)
        self.d2 = ConvBlock(160, 64)
        self.d1 = ConvBlock(96, 32)
        self.d0 = ConvBlock(48, 16)
        self.shape = nn.Conv2d(16, 1, 1)
        # Real-image pretraining predicts a unitless standardized shape.
        # Learn its metric amplitude on VKITTI, independently of vehicle distance.
        self.log_gain = nn.Parameter(torch.tensor(math.log(0.5)))
        self.global_angle = nn.Sequential(
            nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 2)
        )
        self.spatial_angle = nn.Sequential(
            nn.Linear(16 * 9, 64), nn.ReLU(), nn.Linear(64, 2)
        )

    @staticmethod
    def up(x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((x, skip), 1)

    @staticmethod
    def pool(features, mask, cells):
        mask = F.interpolate(mask[:, None], size=features.shape[-2:], mode="nearest")
        numerator = F.adaptive_avg_pool2d(features * mask, cells)
        denominator = F.adaptive_avg_pool2d(mask, cells).clamp_min(1e-6)
        return (numerator / denominator).flatten(1)

    def forward(self, raw, auxiliary=None):
        features, _, _, mask = common(raw)
        e0 = self.e0(features)
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        mid = self.mid(F.avg_pool2d(e2, 2))
        decoded = self.d0(self.up(self.d1(self.up(self.d2(self.up(mid, e2)), e1)), e0))
        shape = centre(self.shape(decoded)[:, 0], mask) * self.log_gain.exp()
        if auxiliary == "G":
            angle = self.global_angle(self.pool(mid, mask, 1))
        elif auxiliary in ("S", "P"):
            angle = self.spatial_angle(self.pool(decoded, mask, 3))
        else:
            return shape
        vector = F.normalize(angle, dim=1)
        return (shape, vector, decoded) if auxiliary == "P" else (shape, vector)

    def initialize_from_realcar(self):
        state = torch.load(
            "runs/two_dataset_v3/B_pretrain.pt", map_location="cpu", weights_only=False
        )["model"]
        own = self.state_dict()
        for name in own:
            if (
                name.startswith(("global_angle.", "spatial_angle."))
                or name == "log_gain"
            ):
                continue
            own[name] = state[name][:, :7] if name == "e0.0.weight" else state[name]
        self.load_state_dict(own)

    def depth_state(self):
        return {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if not k.startswith(("global_angle.", "spatial_angle."))
        }


def spatial_difference_loss(error, valid):
    """Local and broader surface differences, with the same loss in every group."""
    result = []
    for step in (1, 4, 8):
        mh = valid[:, :, step:] * valid[:, :, :-step]
        mv = valid[:, step:, :] * valid[:, :-step, :]
        h = ((error[:, :, step:] - error[:, :, :-step]).abs() * mh).sum()
        v = ((error[:, step:, :] - error[:, :-step, :]).abs() * mv).sum()
        result.append((h + v) / (mh.sum() + mv.sum()).clamp_min(1))
    return torch.stack(result).mean()


def depth_loss(predicted, target, valid):
    error = centre(predicted, valid) - target
    return per_mean(error.abs(), valid).mean() + spatial_difference_loss(error, valid)


@torch.no_grad()
def evaluate(model, data, auxiliary):
    model.eval()
    shape_scores, difference_scores, angle_errors = [], [], []
    for x, target, valid, direction, _ in DataLoader(data, batch_size=BATCH):
        x, target, valid = x.cuda(), target.cuda(), valid.cuda()
        if auxiliary:
            predicted, vector = model(x, "S" if auxiliary == "P" else auxiliary)
            dots = (vector.cpu() * direction).sum(1).clamp(-1, 1)
            angle_errors.extend(torch.acos(dots).mul(180 / math.pi).tolist())
        else:
            predicted = model(x)
        error = centre(predicted, valid) - target
        shape_scores.extend(per_mean(error.abs(), valid).tolist())
        difference_scores.append(spatial_difference_loss(error, valid).item())
    return dict(
        shape_mae_m=float(np.mean(shape_scores)),
        difference_loss_m=float(np.mean(difference_scores)),
        angle_mae_deg=float(np.mean(angle_errors)) if angle_errors else None,
    )


def train_one(train, val, mode, strength, seed):
    tag = f"{mode}_l{strength:g}_seed{seed}"
    folder = RUN / tag
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = AuxShapeNet().cuda()
    model.initialize_from_realcar()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train, batch_size=BATCH, shuffle=True, num_workers=0, generator=generator
    )
    history = []
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        depth_values, angle_values, conflict_fractions = [], [], []
        for x, target, valid, direction, _ in loader:
            x, target, valid, direction = (
                x.cuda(),
                target.cuda(),
                valid.cuda(),
                direction.cuda(),
            )
            if mode == "B":
                predicted = model(x)
                auxiliary_loss = torch.zeros((), device="cuda")
            elif mode == "P":
                predicted, vector, decoded = model(x, "P")
                auxiliary_loss = (1 - (vector * direction).sum(1)).mean()
            else:
                predicted, vector = model(x, mode)
                auxiliary_loss = (1 - (vector * direction).sum(1)).mean()
            primary_loss = depth_loss(predicted, target, valid)
            loss = primary_loss + strength * auxiliary_loss
            optimizer.zero_grad(set_to_none=True)
            if mode == "P":
                # One-sided PCGrad at the spatial decoder feature. Keep the
                # primary depth direction; remove only conflicting auxiliary
                # components. The two output heads retain their usual gradients.
                gd = torch.autograd.grad(primary_loss, decoded, retain_graph=True)[0]
                ga = torch.autograd.grad(auxiliary_loss, decoded, retain_graph=True)[0]
                dot = (gd * ga).sum((1, 2, 3), keepdim=True)
                norm = gd.square().sum((1, 2, 3), keepdim=True).clamp_min(1e-12)
                projected = ga - dot.clamp(max=0) / norm * gd
                combined = gd + strength * projected
                handle = decoded.register_hook(lambda gradient: combined)
                conflict_fractions.append((dot < 0).float().mean().item())
            loss.backward()
            if mode == "P":
                handle.remove()
            optimizer.step()
            depth_values.append(primary_loss.item())
            angle_values.append(auxiliary_loss.item())
        metrics = evaluate(model, val, None if mode == "B" else mode)
        record = dict(
            epoch=epoch,
            depth_loss=float(np.mean(depth_values)),
            angle_loss=float(np.mean(angle_values)),
            projected_sample_fraction=(
                float(np.mean(conflict_fractions)) if conflict_fractions else 0.0
            ),
            **metrics,
        )
        history.append(record)
        with (folder / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(tag, json.dumps(record), flush=True)
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            torch.save(
                dict(
                    model=model.state_dict(),
                    mode=mode,
                    strength=strength,
                    seed=seed,
                    epoch=epoch,
                    validation=metrics,
                ),
                folder / "best.pt",
            )
    return dict(
        tag=tag,
        mode=mode,
        strength=strength,
        seed=seed,
        best_validation_shape_mae_m=best,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screen", "repeat", "project"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    RUN.mkdir(parents=True, exist_ok=True)
    train, val = VehicleData("train"), VehicleData("val")
    if args.stage == "screen":
        protocol = dict(
            date="2026-11-25",
            train_scenes=["Scene01", "Scene02", "Scene06"],
            validation="Scene18",
            evaluation="Scene20",
            training_observations=len(train),
            validation_observations=len(val),
            masks="ground truth for the core training experiment",
            initialization="same angle-free 3DRealCar B_pretrain checkpoint for all groups",
            realcar_angle_labels_used=False,
            inference_angle_input=False,
            epochs=EPOCHS,
            batch=BATCH,
            learning_rate=3e-4,
            seeds=[42, 7, 123],
            screen=[
                dict(mode=m, strength=l)
                for m, l in [("B", 0.0), ("G", 0.1), ("S", 0.1), ("S", 0.3)]
            ],
            selection="Select S strength using seed-42 validation shape MAE, then repeat B/G/S on seeds 7 and 123. Do not choose a seed or mode using Scene20.",
            metric_shape_amplitude="global learned metric gain, independent of coarse distance",
            distance_offset="frozen shared mean_offset_v1, identical for every method",
        )
        (RUN / "protocol.json").write_text(
            json.dumps(protocol, indent=2), encoding="utf-8"
        )
        screen = [
            train_one(train, val, m, l, 42)
            for m, l in [("B", 0.0), ("G", 0.1), ("S", 0.1), ("S", 0.3)]
        ]
        spatial = min(
            (r for r in screen if r["mode"] == "S"),
            key=lambda r: r["best_validation_shape_mae_m"],
        )
        chosen = dict(
            screen=screen,
            spatial_strength=spatial["strength"],
            selected_from="Scene18 validation only",
        )
        (RUN / "selection.json").write_text(
            json.dumps(chosen, indent=2), encoding="utf-8"
        )
    elif args.stage == "project":
        selection = json.loads((RUN / "selection.json").read_text())
        protocol = json.loads((RUN / "protocol.json").read_text())
        protocol["gradient_projection_extension"] = dict(
            reason="Training-only gradient diagnostic found 5/8 batch directions in conflict at the spatial decoder; projection experiment added before evaluating Scene20.",
            method="One-sided auxiliary gradient projection at the decoder feature, independently per sample",
            source="https://arxiv.org/abs/2001.06782",
            strength=selection["spatial_strength"],
            seeds=[42, 7, 123],
        )
        (RUN / "protocol.json").write_text(
            json.dumps(protocol, indent=2), encoding="utf-8"
        )
        train_one(train, val, "P", selection["spatial_strength"], 42)
    else:
        selection = json.loads((RUN / "selection.json").read_text())
        for seed in [7, 123]:
            for mode, strength in [
                ("B", 0.0),
                ("G", 0.1),
                ("S", selection["spatial_strength"]),
                ("P", selection["spatial_strength"]),
            ]:
                train_one(train, val, mode, strength, seed)


if __name__ == "__main__":
    main()
