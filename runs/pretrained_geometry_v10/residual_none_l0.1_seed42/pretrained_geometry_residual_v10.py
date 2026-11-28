"""Frozen real-image features plus a small coordinate-supervised correction."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights

from angle_distill_v5 import (
    GeometryData,
    geometry_loss,
    student_evaluate,
    seed_all,
    log,
)
from fusion_student_v8 import load_five_input, base_folder
from train_canonical_shape_v9 import CoordinateData, coordinate_loss
from train_shape_refiner_v2 import ConvBlock, GlobalShapeNet
from train_two_dataset_v3 import centre, per_mean

RUN = Path("runs/pretrained_geometry_v10")


class RoadCoordinates(Dataset):
    def __init__(self):
        self.base = GeometryData("train")
        self.xyz = np.load(
            "data/canonical_shape_v9/road_train_coordinates.npy", mmap_mode="r"
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, z, v, _ = self.base[i]
        return x, z, v, torch.from_numpy(np.array(self.xyz[i], dtype="float32"))


class GeometryResidual(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.base = load_five_input(base_folder(seed)).eval().requires_grad_(False)
        self.encoder = (
            resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            .eval()
            .requires_grad_(False)
        )
        self.d3 = ConvBlock(512 + 256, 128)
        self.d2 = ConvBlock(128 + 128, 64)
        self.d1 = ConvBlock(64 + 64, 32)
        self.d0 = ConvBlock(32 + 64, 24)
        self.coordinate_head = nn.Conv2d(25, 3, 1)
        self.residual_features = ConvBlock(27, 24)
        self.residual_output = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.residual_output.weight)
        nn.init.zeros_(self.residual_output.bias)
        self.register_buffer(
            "rgb_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "rgb_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        self.encoder.eval()
        return self

    def geometry_features(self, x):
        with torch.no_grad():
            rgb = (x[:, :3] - self.rgb_mean) / self.rgb_std
            e0 = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(rgb)))
            e1 = self.encoder.layer1(self.encoder.maxpool(e0))
            e2 = self.encoder.layer2(e1)
            e3 = self.encoder.layer3(e2)
            e4 = self.encoder.layer4(e3)
        f = self.d3(GlobalShapeNet.up(e4, e3))
        f = self.d2(GlobalShapeNet.up(f, e2))
        f = self.d1(GlobalShapeNet.up(f, e1))
        f = self.d0(GlobalShapeNet.up(f, e0))
        return F.interpolate(f, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def forward_outputs(self, x):
        x = x[:, :5]
        mask = x[:, 4]
        with torch.no_grad():
            base = self.base(x)
        feature = self.geometry_features(x)
        coordinates = self.coordinate_head(torch.cat((feature, x[:, 4:5]), 1))
        prior = centre(x[:, 3] * 80, mask)
        context = torch.cat(
            (feature, (base / 4.5)[:, None], (prior / 4.5)[:, None], x[:, 4:5]), 1
        )
        raw = self.residual_output(self.residual_features(context))[:, 0]
        correction = centre(0.5 * raw.tanh(), mask)
        return base + correction, coordinates, correction

    def shape_forward(self, x):
        return self.forward_outputs(x)[0]


def train(seed, source, strength=0.1, epochs=8):
    RUN.mkdir(exist_ok=True)
    folder = RUN / f"residual_{source}_l{strength:g}_seed{seed}"
    folder.mkdir(exist_ok=True)
    shutil.copy2(__file__, folder / Path(__file__).name)
    seed_all(seed)
    data, val = RoadCoordinates(), GeometryData("val")
    extra = CoordinateData("real" if source == "real" else "vkitti")
    loader = DataLoader(
        data,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 3000),
    )
    extra_loader = DataLoader(
        extra,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 4000),
    )
    model = GeometryResidual(seed).cuda()
    head_parameters = list(model.coordinate_head.parameters())
    other = [
        p
        for p in model.parameters()
        if p.requires_grad and all(p is not q for q in head_parameters)
    ]
    optimizer = torch.optim.AdamW(
        [dict(params=other, lr=3e-4), dict(params=head_parameters, lr=1e-3)]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0)
    baseline = student_evaluate(model, val)
    best = baseline["shape_mae_m"]
    protocol = dict(
        seed=seed,
        source=source,
        epochs=epochs,
        coordinate_strength=strength,
        coordinate_on_main_road=True,
        coordinate_on_auxiliary=source != "none",
        frozen_base=str(base_folder(seed)),
        image_encoder="frozen ImageNet ResNet18; no running-stat updates",
        raw_residual_bound_m=0.5,
        residual_l1_weight=0.05,
        decoder_lr=0.0003,
        coordinate_head_lr=0.001,
        lr_schedule="cosine",
        main_batch=16,
        auxiliary_batch=8,
        inference_inputs="RGB,D0/80,mask; no angle/coordinate/intrinsic inputs",
        inference_networks=2,
        checkpoint_selection="Scene18 shape MAE including initial zero correction",
    )
    (folder / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    def save(epoch, metrics, name="best.pt"):
        torch.save(
            dict(
                model=model.state_dict(),
                kind="pretrained_geometry_residual",
                epoch=epoch,
                validation=metrics,
                **protocol,
            ),
            folder / name,
        )

    save(0, baseline)
    for epoch in range(1, epochs + 1):
        model.train()
        aux = iter(extra_loader)
        losses = []
        geo_losses = []
        deltas = []
        for x, truth, valid, xyz in loader:
            try:
                ex, exyz, ev, _ = next(aux)
            except StopIteration:
                aux = iter(extra_loader)
                ex, exyz, ev, _ = next(aux)
            x, truth, valid, xyz = x.cuda(), truth.cuda(), valid.cuda(), xyz.cuda()
            ex, exyz, ev = ex.cuda(), exyz.cuda(), ev.cuda()
            n = len(x)
            inputs = torch.cat((x, ex))
            flipped = torch.rand(len(inputs), device="cuda") < 0.5
            inputs[flipped] = inputs[flipped].flip(-1)
            truth[flipped[:n]] = truth[flipped[:n]].flip(-1)
            valid[flipped[:n]] = valid[flipped[:n]].flip(-1)
            xyz[flipped[:n]] = xyz[flipped[:n]].flip(-1)
            xyz[flipped[:n], 0] *= -1
            exyz[flipped[n:]] = exyz[flipped[n:]].flip(-1)
            exyz[flipped[n:], 0] *= -1
            ev[flipped[n:]] = ev[flipped[n:]].flip(-1)
            prediction, coords, delta = model.forward_outputs(inputs)
            primary = geometry_loss(prediction[:n], truth, valid)
            coordinate = coordinate_loss(coords[:n], xyz, valid)
            if source != "none":
                coordinate = coordinate + coordinate_loss(coords[n:], exyz, ev)
            anchor = per_mean(delta[:n].abs(), inputs[:n, 4]).mean()
            loss = primary + strength * coordinate + 0.05 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(primary.item())
            geo_losses.append(coordinate.item())
            deltas.append(anchor.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                primary_loss=float(np.mean(losses)),
                coordinate_loss=float(np.mean(geo_losses)),
                mean_abs_correction_m=float(np.mean(deltas)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            save(epoch, metrics)
        scheduler.step()
    save(epochs, metrics, "last.pt")
    return dict(
        source=source,
        seed=seed,
        best_validation_shape_mae_m=best,
        initial_validation_shape_mae_m=baseline["shape_mae_m"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sources", nargs="+", default=["none", "real", "vkitti"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--strength", type=float, default=0.1)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    results = []
    for source in args.sources:
        results.append(train(args.seed, source, args.strength, args.epochs))
        (RUN / f"pilot_seed{args.seed}.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
