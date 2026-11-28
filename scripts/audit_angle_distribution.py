"""Count visible vehicle observations by viewing-angle bin in Virtual KITTI 2."""

from __future__ import annotations

import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path

ARCHIVE = Path("data/vkitti_2.0.3_textgt.tar.gz")
OUTPUT = Path("data/angle_distribution_visible.json")
MIN_PIXELS = 1000
EDGES = list(range(-180, 181, 45))


def rows(archive: tarfile.TarFile, name: str):
    source = archive.extractfile(name)
    if source is None:
        raise FileNotFoundError(name)
    lines = source.read().decode("utf-8-sig").splitlines()
    head = lines[0].split()
    return [{key: value for key, value in zip(head, line.split())} for line in lines[1:] if line.strip()]


def bin_index(alpha: float) -> int:
    deg = math.degrees((alpha + math.pi) % (2 * math.pi) - math.pi)
    return min(7, max(0, int((deg + 180) // 45)))


def main() -> None:
    counts = {"clone": [0] * 8, "all_conditions": [0] * 8}
    tracks = {"clone": [set() for _ in range(8)], "all_conditions": [set() for _ in range(8)]}
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        pose_names = sorted(m.name for m in archive if m.name.endswith("/pose.txt"))
        for name in pose_names:
            scene, condition = name.split("/")[:2]
            base = f"{scene}/{condition}/"
            visible = {
                (int(row["frame"]), int(row["trackID"]))
                for row in rows(archive, base + "bbox.txt")
                if row["cameraID"] == "0" and int(row["number_pixels"]) >= MIN_PIXELS
            }
            for row in rows(archive, name):
                if row["cameraID"] != "0":
                    continue
                frame, track = int(row["frame"]), int(row["trackID"])
                if (frame, track) not in visible:
                    continue
                idx = bin_index(float(row["alpha"]))
                for group in ("all_conditions", "clone") if condition == "clone" else ("all_conditions",):
                    counts[group][idx] += 1
                    tracks[group][idx].add((scene, track))
    result = {
        "source": str(ARCHIVE),
        "camera": 0,
        "minimum_visible_pixels": MIN_PIXELS,
        "bin_edges_degrees": EDGES,
        "observation_counts": counts,
        "distinct_scene_track_counts_per_bin": {
            group: [len(items) for items in bins] for group, bins in tracks.items()
        },
        "note": "Observations in adjacent frames and conditions are correlated; bins are observation angle alpha, not object yaw.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
