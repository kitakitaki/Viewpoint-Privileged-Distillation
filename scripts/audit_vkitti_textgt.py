"""Audit the official Virtual KITTI 2 text ground truth archive.

Reads pose/bbox/info directly from the tarball, without extracting it.
Usage: python scripts/audit_vkitti_textgt.py data/vkitti_2.0.3_textgt.tar.gz
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_MD5 = "855f7f37746e5508f094e522c9cf41f4"
PATH_RE = re.compile(r"(Scene\d+)/(.*?)/(pose|bbox|info)\.txt$")
ANGLE_BIN_EDGES_DEG = [-180, -135, -90, -45, 0, 45, 90, 135, 180]


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(archive: tarfile.TarFile, member: tarfile.TarInfo):
    binary = archive.extractfile(member)
    if binary is None:
        raise ValueError(f"Cannot read {member.name}")
    with io.TextIOWrapper(binary, encoding="utf-8-sig") as source:
        header = next(source).split()
        for line_number, line in enumerate(source, 2):
            fields = line.split()
            if fields:
                if len(fields) != len(header):
                    raise ValueError(
                        f"{member.name}:{line_number}: expected {len(header)} "
                        f"fields, got {len(fields)}"
                    )
                yield dict(zip(header, fields))


def main() -> int:
    archive_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/vkitti_2.0.3_textgt.tar.gz")
    actual_md5 = md5(archive_path)
    if actual_md5 != EXPECTED_MD5:
        raise ValueError(f"MD5 mismatch: {actual_md5} != {EXPECTED_MD5}")

    result: dict[str, object] = {
        "source": "https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/",
        "archive": archive_path.name,
        "md5": actual_md5,
        "angle_bin_edges_deg": ANGLE_BIN_EDGES_DEG,
        "scene_conditions": {},
    }
    scene_counts: dict[str, Counter] = defaultdict(Counter)
    total = Counter()

    with tarfile.open(archive_path, "r:gz") as archive:
        members: dict[tuple[str, str], dict[str, tarfile.TarInfo]] = defaultdict(dict)
        for member in archive.getmembers():
            match = PATH_RE.search(member.name)
            if match:
                scene, condition, kind = match.groups()
                members[(scene, condition)][kind] = member

        for (scene, condition), files in sorted(members.items()):
            if not {"pose", "bbox", "info"}.issubset(files):
                raise ValueError(f"Missing text ground truth: {scene}/{condition}")
            labels = {
                int(row["trackID"]): row["label"]
                for row in rows(archive, files["info"])
            }
            bbox_keys = {
                (int(row["frame"]), int(row["cameraID"]), int(row["trackID"]))
                for row in rows(archive, files["bbox"])
            }
            stats = Counter()
            pose_keys = set()
            angle_bins = [0] * 8
            class_counts = Counter()
            raw_alpha_min = math.inf
            raw_alpha_max = -math.inf
            for row in rows(archive, files["pose"]):
                frame = int(row["frame"])
                camera = int(row["cameraID"])
                track = int(row["trackID"])
                alpha = float(row["alpha"])
                if frame < 0 or camera not in (0, 1) or not math.isfinite(alpha):
                    raise ValueError(f"Invalid pose record in {scene}/{condition}: {row}")
                raw_alpha_min = min(raw_alpha_min, alpha)
                raw_alpha_max = max(raw_alpha_max, alpha)
                if not -math.pi <= alpha <= math.pi:
                    stats["alpha_outside_pi"] += 1
                alpha_wrapped = math.atan2(math.sin(alpha), math.cos(alpha))
                key = frame, camera, track
                if key in pose_keys:
                    raise ValueError(f"Duplicate pose key in {scene}/{condition}: {key}")
                pose_keys.add(key)
                stats["pose_rows"] += 1
                stats[f"camera_{camera}"] += 1
                if key in bbox_keys:
                    stats["pose_bbox_match"] += 1
                class_counts[labels.get(track, "MISSING_INFO")] += 1
                degrees = math.degrees(alpha_wrapped)
                bin_index = min(max(int((degrees + 180) // 45), 0), 7)
                angle_bins[bin_index] += 1
            stats["bbox_rows"] = len(bbox_keys)
            stats["pose_without_bbox"] = len(pose_keys - bbox_keys)
            stats["bbox_without_pose"] = len(bbox_keys - pose_keys)
            stats["track_ids"] = len(labels)
            result["scene_conditions"][f"{scene}/{condition}"] = {
                **stats,
                "angle_bin_counts": angle_bins,
                "vehicle_class_counts": class_counts,
                "raw_alpha_min": raw_alpha_min,
                "raw_alpha_max": raw_alpha_max,
            }
            scene_counts[scene].update(stats)
            total.update(stats)

    result["scene_totals"] = {scene: dict(counts) for scene, counts in sorted(scene_counts.items())}
    result["totals"] = dict(total)
    output = archive_path.parent / "textgt_audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"md5": actual_md5, "scene_totals": result["scene_totals"], "totals": result["totals"], "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
