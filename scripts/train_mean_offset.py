"""Train one shared per-vehicle metric distance correction, independent of angle."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path("data/vehicle_rois")
TARGETS = Path("data/manifests/vehicle_mean_targets.csv")
VEHICLES = Path("data/manifests/vehicles.csv")
RUN = Path("runs/mean_offset_v1")
BATCH = 32
EPOCHS = 15


class MeanDataset(Dataset):
    def __init__(self, split: str) -> None:
        self.inputs = np.load(ROOT / f"{split}_inputs.npy", mmap_mode="r")
        with TARGETS.open(newline="", encoding="utf-8") as source:
            self.rows = [row for row in csv.DictReader(source) if row["split"] == split]
        assert len(self.rows) == len(self.inputs)
        with VEHICLES.open(newline="", encoding="utf-8") as source:
            manifest = [row for row in csv.DictReader(source) if row["split"] == split]
        keys = lambda rows: [(row["scene"], row["frame"], row["track_id"]) for row in rows]
        assert keys(self.rows) == keys(manifest)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(np.array(self.inputs[index], dtype=np.float32))
        target = torch.tensor(float(self.rows[index]["mean_target_m"]), dtype=torch.float32)
        return image, target


class MeanOffsetNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(5, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.output = nn.Sequential(nn.Linear(34, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        mask = F.interpolate(inputs[:, 4:5], size=features.shape[-2:], mode="nearest")
        pooled = (features * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)
        coarse_mean = (inputs[:, 3:4] * inputs[:, 4:5]).sum((2, 3)) / inputs[:, 4:5].sum((2, 3)).clamp_min(1)
        area = inputs[:, 4:5].mean((2, 3))
        return self.output(torch.cat((pooled, coarse_mean, area), dim=1))[:, 0]


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    errors = []
    baseline = []
    for images, target in loader:
        prediction = model(images.to(device)).cpu()
        errors.extend((prediction - target).abs().tolist())
        baseline.extend(target.abs().tolist())
    return {"baseline_mean_mae_m": float(np.mean(baseline)), "corrected_mean_mae_m": float(np.mean(errors))}


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    RUN.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = DataLoader(MeanDataset("train"), batch_size=BATCH, shuffle=True, num_workers=0)
    val = DataLoader(MeanDataset("val"), batch_size=BATCH, num_workers=0)
    model = MeanOffsetNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    (RUN / "history.jsonl").write_text("", encoding="utf-8")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for images, target in train:
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images)
            loss = (prediction - target).abs().mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        metrics = evaluate(model, val, device)
        record = {"epoch": epoch, "train_mae_m": float(np.mean(losses)), **metrics}
        with (RUN / "history.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if metrics["corrected_mean_mae_m"] < best:
            best = metrics["corrected_mean_mae_m"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": metrics}, RUN / "best.pt")


if __name__ == "__main__":
    main()
