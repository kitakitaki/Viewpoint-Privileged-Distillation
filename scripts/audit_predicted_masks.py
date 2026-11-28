"""Audit off-the-shelf vehicle masks on a fixed, evenly spaced VKITTI subset."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn


ROOT = Path("data/vkitti2_selected")
FRAMES = Path("data/manifests/frames.csv")
VEHICLES = Path("data/manifests/vehicles.csv")
RUN = Path("runs/predicted_mask_audit")
VEHICLE_LABELS = {3, 6, 8}  # COCO car, bus, truck


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    frame_limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    RUN.mkdir(parents=True, exist_ok=True)
    with FRAMES.open(newline="", encoding="utf-8") as source:
        all_frames = [row for row in csv.DictReader(source) if row["split"] == split]
    by_frame = defaultdict(list)
    with VEHICLES.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["split"] == split:
                by_frame[(row["scene"], row["frame"])].append(row)
    eligible_frames = [row for row in all_frames if by_frame[(row["scene"], row["frame"])]]
    selected = np.linspace(0, len(eligible_frames) - 1, min(frame_limit, len(eligible_frames)), dtype=int)
    frames = [eligible_frames[index] for index in selected]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights).to(device).eval()
    observations = []
    predicted_count = matched_count = 0
    with torch.no_grad():
        for index, frame in enumerate(frames):
            scene, number = frame["scene"], frame["frame"]
            with Image.open(ROOT / frame["rgb_path"]) as source:
                image = torch.from_numpy(np.asarray(source.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255)
            prediction = model([image.to(device)])[0]
            chosen = [i for i, (label, score) in enumerate(zip(prediction["labels"].tolist(), prediction["scores"].tolist()))
                      if label in VEHICLE_LABELS and score >= 0.5]
            masks = [(prediction["masks"][i, 0].cpu().numpy() >= 0.5) for i in chosen]
            masks = [mask for mask in masks if mask.sum() >= 1000]
            predicted_count += len(masks)
            with Image.open(ROOT / frame["mask_path"]) as source:
                truth = np.asarray(source)
            labels = by_frame[(scene, number)]
            targets = [(truth == int(row["track_id"]) + 1) for row in labels]
            ious = np.zeros((len(targets), len(masks)), dtype=np.float32)
            for i, target in enumerate(targets):
                for j, mask in enumerate(masks):
                    ious[i, j] = np.logical_and(target, mask).sum() / np.logical_or(target, mask).sum()
            matches = {}
            pairs = sorted(((float(ious[i, j]), i, j) for i in range(len(targets)) for j in range(len(masks))), reverse=True)
            used_predictions = set()
            for iou, i, j in pairs:
                if iou < 0.5:
                    break
                if i not in matches and j not in used_predictions:
                    matches[i] = j
                    used_predictions.add(j)
            matched_count += len(matches)
            for i, row in enumerate(labels):
                observations.append({
                    "scene": scene, "frame": number, "track_id": row["track_id"],
                    "class": row["class"], "best_iou": float(ious[i].max()) if len(masks) else 0.0,
                    "matched_iou50": int(i in matches),
                })
            if (index + 1) % 20 == 0:
                print(f"{split}: {index + 1}/{len(frames)} frames", flush=True)
    summary = {
        "split": split, "frames": len(frames), "ground_truth_vehicles": len(observations),
        "predicted_vehicles": predicted_count, "matched_iou50": matched_count,
        "recall_iou50": matched_count / len(observations),
        "precision_iou50": matched_count / predicted_count,
        "mean_best_iou": float(np.mean([row["best_iou"] for row in observations])),
        "score_threshold": 0.5, "mask_threshold": 0.5, "min_predicted_pixels": 1000,
    }
    (RUN / f"summary_{split}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (RUN / f"vehicles_{split}.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
