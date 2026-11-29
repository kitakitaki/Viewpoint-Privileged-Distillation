"""Train a global-context shape predictor that must beat flat vehicle depth."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from train_shape_refiner import VehicleShapeDataset


BATCH = 16
EPOCHS = 15


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1), nn.ReLU(inplace=True),
        )


class GlobalShapeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.e0 = ConvBlock(7, 24)
        self.e1 = ConvBlock(24, 48)
        self.e2 = ConvBlock(48, 96)
        self.e3 = ConvBlock(96, 128)
        self.middle = ConvBlock(128, 128)
        self.d3 = ConvBlock(256, 96)
        self.d2 = ConvBlock(192, 48)
        self.d1 = ConvBlock(96, 24)
        self.d0 = ConvBlock(48, 24)
        self.output = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def up(image: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat((F.interpolate(image, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), dim=1)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e0 = self.e0(inputs)
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        middle = self.middle(F.avg_pool2d(e3, 2))
        image = self.d3(self.up(middle, e3))
        image = self.d2(self.up(image, e2))
        image = self.d1(self.up(image, e1))
        image = self.d0(self.up(image, e0))
        raw_shape = self.output(image)[:, 0]
        count = mask.sum((1, 2)).clamp_min(1)
        predicted_shape = (raw_shape - (raw_shape * mask).sum((1, 2))[:, None, None] / count[:, None, None]) * mask
        coarse = inputs[:, 3] * 80
        coarse_shape = (coarse - (coarse * mask).sum((1, 2))[:, None, None] / count[:, None, None]) * mask
        return predicted_shape - coarse_shape


def gradient_error(difference: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    horizontal = mask[:, :, 1:] * mask[:, :, :-1]
    vertical = mask[:, 1:, :] * mask[:, :-1, :]
    h = ((difference[:, :, 1:] - difference[:, :, :-1]).abs() * horizontal).sum()
    v = ((difference[:, 1:, :] - difference[:, :-1, :]).abs() * vertical).sum()
    return (h + v) / (horizontal.sum() + vertical.sum()).clamp_min(1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    shape_errors, flat_errors = [], []
    for inputs, target, valid, _ in loader:
        inputs, target, mask = inputs.to(device), target.to(device), valid.to(device).float()
        correction = model(inputs, mask)
        shape_errors.extend((((correction - target).abs() * mask).sum((1, 2)) / mask.sum((1, 2))).tolist())
        coarse = inputs[:, 3] * 80
        coarse_shape = (coarse - (coarse * mask).sum((1, 2))[:, None, None] / mask.sum((1, 2))[:, None, None]) * mask
        flat_errors.extend((((target + coarse_shape).abs() * mask).sum((1, 2)) / mask.sum((1, 2))).tolist())
    return {"refined_shape_mae_m": float(np.mean(shape_errors)), "flat_shape_mae_m": float(np.mean(flat_errors))}


def main() -> None:
    mode = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    suffix = f"_seed{seed}" if seed != 42 else ""
    run = Path(f"runs/shape_refiner_v2_{mode}{suffix}")
    run.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = DataLoader(VehicleShapeDataset("train", mode), batch_size=BATCH, shuffle=True, num_workers=0)
    val = DataLoader(VehicleShapeDataset("val", mode), batch_size=BATCH, num_workers=0)
    model = GlobalShapeNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    (run / "history.jsonl").write_text("", encoding="utf-8")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for inputs, target, valid, _ in train:
            inputs, target, mask = inputs.to(device), target.to(device), valid.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            correction = model(inputs, mask)
            difference = correction - target
            shape_loss = (difference.abs() * mask).sum() / mask.sum()
            loss = shape_loss + 2 * gradient_error(difference, mask)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        metrics = evaluate(model, val, device)
        record = {"mode": mode, "epoch": epoch, "train_loss": float(np.mean(losses)), **metrics}
        with (run / "history.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if metrics["refined_shape_mae_m"] < best:
            best = metrics["refined_shape_mae_m"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": metrics}, run / "best.pt")


if __name__ == "__main__":
    main()
