"""Train a masked, flip-augmented angle head with balanced view sampling."""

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path("data/vkitti2_selected")
MANIFEST = Path("data/manifests/vehicles.csv")
RUN = Path("runs/viewpoint_v2")
SIZE = 224
BATCH = 32
EPOCHS = 12
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class MaskedVehicleDataset(Dataset):
    def __init__(self, split: str, augment: bool = False) -> None:
        self.augment = augment
        with MANIFEST.open(newline="", encoding="utf-8") as source:
            self.rows = [row for row in csv.DictReader(source) if row["split"] == split]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        scene, frame = row["scene"], int(row["frame"])
        base = ROOT / scene / "clone" / "frames"
        box = (int(row["left"]), int(row["top"]), int(row["right"]) + 1, int(row["bottom"]) + 1)
        with Image.open(base / "rgb" / "Camera_0" / f"rgb_{frame:05d}.jpg") as source:
            rgb = np.asarray(source.convert("RGB").crop(box), dtype=np.uint8).copy()
        with Image.open(base / "instanceSegmentation" / "Camera_0" / f"instancegt_{frame:05d}.png") as source:
            mask = np.asarray(source.crop(box)) == int(row["track_id"]) + 1
        rgb[~mask] = 128
        crop = Image.fromarray(rgb)
        alpha = float(row["alpha_rad"])
        if self.augment and random.random() < 0.5:
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            alpha = -alpha
        crop.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (SIZE, SIZE), (128, 128, 128))
        canvas.paste(crop, ((SIZE - crop.width) // 2, (SIZE - crop.height) // 2))
        image = torch.from_numpy(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255)
        direction = torch.tensor([math.cos(alpha), math.sin(alpha)], dtype=torch.float32)
        return (image - MEAN) / STD, direction


class ViewpointNetV2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.encoder.fc.in_features, 2))
        for name, parameter in self.encoder.named_parameters():
            parameter.requires_grad = name.startswith("layer4") or name.startswith("fc")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(image), dim=1)


@torch.no_grad()
def circular_mae(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    errors = []
    for image, direction in loader:
        prediction = model(image.to(device))
        dot = (prediction * direction.to(device)).sum(1).clamp(-1, 1)
        errors.extend(torch.rad2deg(torch.acos(dot)).cpu().tolist())
    return float(np.mean(errors))


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    RUN.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = MaskedVehicleDataset("train", augment=True)
    val = DataLoader(MaskedVehicleDataset("val"), batch_size=BATCH, num_workers=0)
    angles = np.array([float(row["alpha_rad"]) for row in train.rows])
    bins = np.clip(np.floor((angles + math.pi) / (math.pi / 4)).astype(int), 0, 7)
    counts = np.bincount(bins, minlength=8)
    weights = 1 / np.sqrt(counts[bins])
    sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    loader = DataLoader(train, batch_size=BATCH, sampler=sampler, num_workers=0)
    model = ViewpointNetV2().to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.layer4.parameters(), "lr": 1e-5},
        {"params": model.encoder.fc.parameters(), "lr": 1e-4},
    ], weight_decay=1e-4)
    best = float("inf")
    (RUN / "history.jsonl").write_text("", encoding="utf-8")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for frozen in (model.encoder.bn1, model.encoder.layer1, model.encoder.layer2, model.encoder.layer3):
            frozen.eval()
        losses = []
        for image, direction in loader:
            image, direction = image.to(device), direction.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(image)
            loss = (1 - (prediction * direction).sum(1)).mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        mae = circular_mae(model, val, device)
        record = {"epoch": epoch, "train_cosine_loss": float(np.mean(losses)), "val_circular_mae_deg": mae}
        with (RUN / "history.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if mae < best:
            best = mae
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_circular_mae_deg": mae}, RUN / "best.pt")


if __name__ == "__main__":
    main()
