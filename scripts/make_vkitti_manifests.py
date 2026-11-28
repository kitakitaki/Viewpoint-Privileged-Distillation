"""Create fixed scene-level frame and vehicle manifests from official VKITTI 2 archives.

Run from the project root:
    python scripts/make_vkitti_manifests.py

The CSVs list official relative paths. RGB and depth archives can be downloaded
and selectively extracted later without changing the split.
"""

from __future__ import annotations

import csv
import json
import math
import tarfile
from collections import Counter
from pathlib import Path


TEXTGT = Path("data/vkitti_2.0.3_textgt.tar.gz")
INSTANCE = Path("data/vkitti_2.0.3_instanceSegmentation.tar")
OUTPUT = Path("data/manifests")
SPLIT = {
    "Scene01": "train",
    "Scene02": "train",
    "Scene06": "train",
    "Scene18": "val",
    "Scene20": "test",
}
MIN_VISIBLE_PIXELS = 1000


def read_table(archive: tarfile.TarFile, name: str) -> list[dict[str, str]]:
    source = archive.extractfile(name)
    if source is None:
        raise FileNotFoundError(name)
    lines = source.read().decode("utf-8-sig").splitlines()
    columns = lines[0].split()
    return [dict(zip(columns, line.split())) for line in lines[1:] if line.strip()]


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames: list[dict[str, object]] = []
    vehicles: list[dict[str, object]] = []
    with tarfile.open(INSTANCE) as masks, tarfile.open(TEXTGT, "r:gz") as labels:
        mask_names = {
            member.name
            for member in masks
            if member.name.endswith(".png") and "/clone/frames/instanceSegmentation/Camera_0/" in member.name
        }
        for scene, split in SPLIT.items():
            root = f"{scene}/clone"
            info = {
                int(row["trackID"]): row["label"]
                for row in read_table(labels, f"{root}/info.txt")
            }
            poses = {
                (int(row["frame"]), int(row["trackID"])): float(row["alpha"])
                for row in read_table(labels, f"{root}/pose.txt")
                if row["cameraID"] == "0"
            }
            boxes = [
                row for row in read_table(labels, f"{root}/bbox.txt")
                if row["cameraID"] == "0" and int(row["number_pixels"]) >= MIN_VISIBLE_PIXELS
            ]
            counts: Counter[int] = Counter()
            for row in boxes:
                frame = int(row["frame"])
                track = int(row["trackID"])
                alpha = poses[(frame, track)]
                vehicles.append({
                    "split": split,
                    "scene": scene,
                    "condition": "clone",
                    "camera": 0,
                    "frame": frame,
                    "track_id": track,
                    "class": info[track],
                    "alpha_rad": math.atan2(math.sin(alpha), math.cos(alpha)),
                    "visible_pixels": int(row["number_pixels"]),
                    "occupancy_ratio": float(row["occupancy_ratio"]),
                    "truncation_ratio": float(row["truncation_ratio"]),
                    "left": int(row["left"]),
                    "right": int(row["right"]),
                    "top": int(row["top"]),
                    "bottom": int(row["bottom"]),
                })
                counts[frame] += 1

            scene_masks = sorted(name for name in mask_names if name.startswith(root + "/"))
            for mask_name in scene_masks:
                frame = int(Path(mask_name).stem.split("_")[-1])
                frames.append({
                    "split": split,
                    "scene": scene,
                    "condition": "clone",
                    "camera": 0,
                    "frame": frame,
                    "rgb_path": f"{root}/frames/rgb/Camera_0/rgb_{frame:05d}.jpg",
                    "depth_path": f"{root}/frames/depth/Camera_0/depth_{frame:05d}.png",
                    "mask_path": mask_name,
                    "eligible_vehicles": counts[frame],
                })

    frames.sort(key=lambda row: (str(row["scene"]), int(row["frame"])))
    vehicles.sort(key=lambda row: (str(row["scene"]), int(row["frame"]), int(row["track_id"])))
    write_csv(OUTPUT / "frames.csv", frames, list(frames[0]))
    write_csv(OUTPUT / "vehicles.csv", vehicles, list(vehicles[0]))
    report = {
        "split_by_original_scene": SPLIT,
        "conditions": ["clone"],
        "camera": 0,
        "minimum_visible_pixels": MIN_VISIBLE_PIXELS,
        "frames_by_split": dict(Counter(str(row["split"]) for row in frames)),
        "vehicles_by_split": dict(Counter(str(row["split"]) for row in vehicles)),
        "frames_by_scene": dict(Counter(str(row["scene"]) for row in frames)),
        "vehicles_by_scene": dict(Counter(str(row["scene"]) for row in vehicles)),
        "classes": dict(Counter(str(row["class"]) for row in vehicles)),
        "note": "Adjacent frames are correlated; counts are not independent vehicles.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
