"""Train the first full-image metric depth baseline on selected VKITTI 2 frames.

Run after extracting RGB/depth/masks:
    D:\Ananconda\envs\sdc-depth\python.exe scripts\train_depth_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path("data/vkitti2_selected")
MANIFEST = Path("data/manifests/frames.csv")
RUN = Path("runs/depth_baseline_v1")
WIDTH, HEIGHT = 640, 192
MAX_DEPTH = 80.0
BATCH_SIZE = 8
EPOCHS = 12
SEED = 42


class FrameDataset(Dataset):
    def __init__(self, split: str):
        with MANIFEST.open(newline="", encoding="utf-8") as source:
            self.rows = [row for row in csv.DictReader(source) if row["split"] == split]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        with Image.open(ROOT / row["rgb_path"]) as image:
            rgb = np.asarray(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        with Image.open(ROOT / row["depth_path"]) as image:
            depth = np.asarray(image.resize((WIDTH, HEIGHT), Image.Resampling.NEAREST), dtype=np.float32) / 100.0
        rgb = torch.from_numpy(rgb.transpose(2, 0, 1))
        depth = torch.from_numpy(depth[None])
        return rgb, depth


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DepthNet(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        self.up16 = block(512 + 256, 256)
        self.up8 = block(256 + 128, 128)
        self.up4 = block(128 + 64, 64)
        self.up2 = block(64 + 64, 32)
        self.out = nn.Conv2d(32, 1, 1)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = (image - self.rgb_mean) / self.rgb_std
        x2 = self.stem(image)
        x4 = self.layer1(self.pool(x2))
        x8 = self.layer2(x4)
        x16 = self.layer3(x8)
        x32 = self.layer4(x16)
        x = self.up16(torch.cat([F.interpolate(x32, size=x16.shape[-2:], mode="bilinear", align_corners=False), x16], 1))
        x = self.up8(torch.cat([F.interpolate(x, size=x8.shape[-2:], mode="bilinear", align_corners=False), x8], 1))
        x = self.up4(torch.cat([F.interpolate(x, size=x4.shape[-2:], mode="bilinear", align_corners=False), x4], 1))
        x = self.up2(torch.cat([F.interpolate(x, size=x2.shape[-2:], mode="bilinear", align_corners=False), x2], 1))
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=False)
        return MAX_DEPTH * torch.sigmoid(self.out(x))


def valid_pixels(depth: torch.Tensor) -> torch.Tensor:
    return (depth > 0.1) & (depth <= MAX_DEPTH)


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    absrel_sum = squared_sum = log_sum = pixels = 0.0
    for image, depth in loader:
        image, depth = image.to(device), depth.to(device)
        prediction = model(image)
        valid = valid_pixels(depth)
        error = prediction[valid] - depth[valid]
        absrel_sum += (error.abs() / depth[valid]).sum().item()
        squared_sum += error.square().sum().item()
        log_sum += (torch.log1p(prediction[valid]) - torch.log1p(depth[valid])).abs().sum().item()
        pixels += valid.sum().item()
    return {"absrel": absrel_sum / pixels, "rmse": (squared_sum / pixels) ** 0.5, "log_mae": log_sum / pixels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Overfit 20 training frames before the full run")
    parser.add_argument("--epochs", type=int, help="Override the default epoch count")
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    run = Path("runs/depth_baseline_smoke") if args.smoke else RUN
    run.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_data = FrameDataset("train")
    val_data = FrameDataset("val")
    if args.smoke:
        train_data = Subset(train_data, range(20))
        val_data = train_data
    train = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val = DataLoader(val_data, batch_size=BATCH_SIZE, num_workers=0)
    model = DepthNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best = float("inf")
    epochs = args.epochs or (30 if args.smoke else EPOCHS)
    config = {"width": WIDTH, "height": HEIGHT, "max_depth": MAX_DEPTH, "batch_size": BATCH_SIZE, "epochs": epochs, "lr": args.lr, "seed": SEED, "smoke": args.smoke}
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run / "history.jsonl").write_text("", encoding="utf-8")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for image, depth in train:
            image, depth = image.to(device), depth.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                prediction = model(image)
                valid = valid_pixels(depth)
                loss = (torch.log1p(prediction[valid]) - torch.log1p(depth[valid])).abs().mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        metrics = validate(model, val, device)
        record = {"epoch": epoch, "train_log_mae": float(np.mean(losses)), **metrics}
        with (run / "history.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if metrics["absrel"] < best:
            best = metrics["absrel"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config, "val": metrics}, run / "best.pt")


if __name__ == "__main__":
    main()
