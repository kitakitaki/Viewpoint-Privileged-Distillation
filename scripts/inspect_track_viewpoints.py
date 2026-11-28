"""Check viewpoint coverage of the same tracked vehicle in VKITTI2 clone sequences."""

from __future__ import annotations

import io
import json
import math
import sys
import tarfile
from collections import defaultdict
from pathlib import Path


def circular_span(angles: list[float]) -> float:
    values = sorted(angle % (2 * math.pi) for angle in angles)
    if len(values) < 2:
        return 0.0
    gaps = [right - left for left, right in zip(values, values[1:])]
    gaps.append(values[0] + 2 * math.pi - values[-1])
    return 2 * math.pi - max(gaps)


def main() -> None:
    archive_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/vkitti_2.0.3_textgt.tar.gz")
    summary = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            if not member.name.endswith("/clone/pose.txt"):
                continue
            scene = next(part for part in member.name.split("/") if part.startswith("Scene"))
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(member.name)
            tracks: dict[int, list[float]] = defaultdict(list)
            with io.TextIOWrapper(source, encoding="utf-8-sig") as text:
                header = next(text).split()
                camera_index = header.index("cameraID")
                track_index = header.index("trackID")
                alpha_index = header.index("alpha")
                for line in text:
                    fields = line.split()
                    if fields and fields[camera_index] == "0":
                        tracks[int(fields[track_index])].append(float(fields[alpha_index]))
            spans = [circular_span(angles) for angles in tracks.values() if len(angles) >= 3]
            summary[scene] = {
                "left_camera_tracks": len(tracks),
                "tracks_with_at_least_3_frames": len(spans),
                "span_at_least_30_deg": sum(span >= math.radians(30) for span in spans),
                "span_at_least_60_deg": sum(span >= math.radians(60) for span in spans),
                "max_span_deg": round(max(map(math.degrees, spans), default=0), 2),
            }
    output = archive_path.parent / "track_angle_coverage.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
