"""Train matched vehicle shape refiners with constant, predicted, or true angle.

Run after caching D0 and evaluating the viewpoint head on train/val/test:
    python scripts/train_shape_refiner.py B
    python scripts/train_shape_refiner.py C
    python scripts/train_shape_refiner.py D
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path("data/vkitti2_selected")
DEPTH_CACHE = Path("data/depth_baseline_predictions")
ROI_CACHE = Path("data/vehicle_rois")
MANIFEST = Path("data/manifests/vehicles.csv")
ANGLE_RUN = Path("runs/viewpoint_v1")
SIZE = 128
BATCH = 32
EPOCHS = 10
SEED = 42


class VehicleShapeDataset(Dataset):
    def __init__(self, split: str, mode: str, use_cache: bool = True) -> None:
        self.mode = mode
        with MANIFEST.open(newline="", encoding="utf-8") as source:
            self.rows = [row for row in csv.DictReader(source) if row["split"] == split]
        if mode in ("C", "E"):
            angle_path = (Path("runs/viewpoint_oof") / "predictions_train.csv") if mode == "E" and split == "train" else (ANGLE_RUN / f"predictions_{split}.csv")
            with angle_path.open(newline="", encoding="utf-8") as source:
                self.angles = {
                    (row["scene"], row["frame"], row["track_id"]): (float(row["pred_cos"]), float(row["pred_sin"]))
                    for row in csv.DictReader(source)
                }
        self.cached = use_cache and all((ROI_CACHE / f"{split}_{name}.npy").exists() for name in ("inputs", "target", "valid"))
        if self.cached:
            self.inputs = np.load(ROI_CACHE / f"{split}_inputs.npy", mmap_mode="r")
            self.targets = np.load(ROI_CACHE / f"{split}_target.npy", mmap_mode="r")
            self.valid = np.load(ROI_CACHE / f"{split}_valid.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        scene, frame, track = row["scene"], int(row["frame"]), int(row["track_id"])
        if self.cached:
            common = np.array(self.inputs[index], dtype=np.float32)
            target = np.array(self.targets[index], dtype=np.float32)
            valid = np.array(self.valid[index], dtype=bool)
            coarse = common[3] * 80
        else:
            base = ROOT / scene / "clone" / "frames"
            with Image.open(base / "rgb" / "Camera_0" / f"rgb_{frame:05d}.jpg") as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                box_width = int(row["right"]) - int(row["left"]) + 1
                box_height = int(row["bottom"]) - int(row["top"]) + 1
                side = 1.25 * max(box_width, box_height)
                center_x = (int(row["left"]) + int(row["right"])) / 2
                center_y = (int(row["top"]) + int(row["bottom"])) / 2
                box = tuple(round(value) for value in (
                    center_x - side / 2, center_y - side / 2,
                    center_x + side / 2, center_y + side / 2,
                ))
                rgb = np.asarray(rgb.crop(box).resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255
            with Image.open(base / "depth" / "Camera_0" / f"depth_{frame:05d}.png") as image:
                truth = np.asarray(image.crop(box).resize((SIZE, SIZE), Image.Resampling.NEAREST), dtype=np.float32) / 100
            with Image.open(base / "instanceSegmentation" / "Camera_0" / f"instancegt_{frame:05d}.png") as image:
                mask = np.asarray(image.crop(box).resize((SIZE, SIZE), Image.Resampling.NEAREST)) == track + 1
            coarse = np.load(DEPTH_CACHE / scene / f"depth_{frame:05d}.npy")
            scale_x, scale_y = coarse.shape[1] / width, coarse.shape[0] / height
            coarse_box = tuple(round(value * scale) for value, scale in zip(box, (scale_x, scale_y, scale_x, scale_y)))
            coarse = np.asarray(Image.fromarray(coarse).crop(coarse_box).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
            valid = mask & (truth > 0.1) & (truth <= 80)
            residual = truth - coarse
            target = residual - residual[valid].mean()
            common = np.concatenate((rgb.transpose(2, 0, 1), coarse[None] / 80, mask[None]), axis=0)
        if self.mode == "B":
            angle = (0.0, 0.0)
        elif self.mode in ("C", "E"):
            angle = self.angles[(scene, row["frame"], row["track_id"])]
        else:
            alpha = float(row["alpha_rad"])
            angle = (math.cos(alpha), math.sin(alpha))
        angle_maps = np.broadcast_to(np.array(angle, dtype=np.float32)[:, None, None], (2, SIZE, SIZE))
        inputs = np.concatenate((common, angle_maps), axis=0).copy()
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(target.astype(np.float32)),
            torch.from_numpy(valid),
            torch.from_numpy(coarse.astype(np.float32)),
        )


class ShapeRefiner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers = []
        channels = 7
        for _ in range(4):
            layers.extend((nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(inplace=True)))
            channels = 32
        layers.append(nn.Conv2d(32, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raw = self.net(image)[:, 0]
        mean = (raw * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
        return (raw - mean[:, None, None]) * mask


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    baseline, refined, instances = 0.0, 0.0, 0
    for inputs, target, valid, _ in loader:
        inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
        correction = model(inputs, valid.float())
        baseline += ((target.abs() * valid).sum((1, 2)) / valid.sum((1, 2))).sum().item()
        refined += (((correction - target).abs() * valid).sum((1, 2)) / valid.sum((1, 2))).sum().item()
        instances += len(inputs)
    return {"baseline_shape_mae_m": baseline / instances, "refined_shape_mae_m": refined / instances}


def main() -> None:
    mode = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else SEED
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    suffix = f"_seed{seed}" if seed != SEED else ""
    run = Path(f"runs/shape_refiner_{mode}{suffix}")
    run.mkdir(parents=True, exist_ok=True)
    train = DataLoader(VehicleShapeDataset("train", mode), batch_size=BATCH, shuffle=True, num_workers=0)
    val = DataLoader(VehicleShapeDataset("val", mode), batch_size=BATCH, num_workers=0)
    model = ShapeRefiner().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    (run / "history.jsonl").write_text("", encoding="utf-8")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for inputs, target, valid, _ in train:
            inputs, target, valid = inputs.to(device), target.to(device), valid.to(device)
            optimizer.zero_grad(set_to_none=True)
            correction = model(inputs, valid.float())
            loss = ((correction - target).abs() * valid).sum() / valid.sum()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        metrics = validate(model, val, device)
        record = {"mode": mode, "epoch": epoch, "train_shape_mae_m": float(np.mean(losses)), **metrics}
        with (run / "history.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if metrics["refined_shape_mae_m"] < best:
            best = metrics["refined_shape_mae_m"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": metrics}, run / "best.pt")


if __name__ == "__main__":
    main()
