"""Train a vehicle observation-angle predictor from RGB crops.

Run after extracting RGB images:
    D:\Ananconda\envs\sdc-depth\python.exe scripts\train_viewpoint.py
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path("data/vkitti2_selected")
MANIFEST = Path("data/manifests/vehicles.csv")
RUN = Path("runs/viewpoint_v1")
SIZE = 224
BATCH = 32
EPOCHS = 12
SEED = 42
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class VehicleDataset(Dataset):
    def __init__(self, split: str) -> None:
        with MANIFEST.open(newline="", encoding="utf-8") as source:
            self.rows = [row for row in csv.DictReader(source) if row["split"] == split]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        scene, frame = row["scene"], int(row["frame"])
        image_path = ROOT / scene / "clone" / "frames" / "rgb" / "Camera_0" / f"rgb_{frame:05d}.jpg"
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            box = (int(row["left"]), int(row["top"]), int(row["right"]) + 1, int(row["bottom"]) + 1)
            crop = image.crop(box)
            crop.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
            canvas = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
            canvas.paste(crop, ((SIZE - crop.width) // 2, (SIZE - crop.height) // 2))
            rgb = torch.from_numpy(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        alpha = float(row["alpha_rad"])
        direction = torch.tensor([math.cos(alpha), math.sin(alpha)], dtype=torch.float32)
        return (rgb - MEAN) / STD, direction


class ViewpointNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder.fc = nn.Linear(self.encoder.fc.in_features, 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(image), dim=1)


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    total_degrees = 0.0
    total = 0
    for image, direction in loader:
        image, direction = image.to(device), direction.to(device)
        estimate = model(image)
        dot = (estimate * direction).sum(1).clamp(-1, 1)
        total_degrees += torch.rad2deg(torch.acos(dot)).sum().item()
        total += len(image)
    return total_degrees / total


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    RUN.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = DataLoader(VehicleDataset("train"), batch_size=BATCH, shuffle=True, num_workers=0)
    val = DataLoader(VehicleDataset("val"), batch_size=BATCH, num_workers=0)
    model = ViewpointNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for image, direction in train:
            image, direction = image.to(device), direction.to(device)
            optimizer.zero_grad(set_to_none=True)
            estimate = model(image)
            loss = (1 - (estimate * direction).sum(1)).mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        mae_deg = validate(model, val, device)
        record = {"epoch": epoch, "train_cosine_loss": float(np.mean(losses)), "val_circular_mae_deg": mae_deg}
        with (RUN / "history.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if mae_deg < best:
            best = mae_deg
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_circular_mae_deg": mae_deg}, RUN / "best.pt")


if __name__ == "__main__":
    main()
