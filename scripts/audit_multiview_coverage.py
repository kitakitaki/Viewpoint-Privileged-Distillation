"""Audit same-track view coverage when the vehicle is large enough to assess shape."""

from __future__ import annotations

import json
import math
import tarfile
from collections import defaultdict
from pathlib import Path

from inspect_track_viewpoints import circular_span


ARCHIVE = Path("data/vkitti_2.0.3_textgt.tar.gz")
OUTPUT = Path("data/multiview_coverage_visible.json")
MIN_PIXELS = 1000
MIN_FRAMES = 3


def read_table(archive: tarfile.TarFile, name: str) -> tuple[list[str], list[list[str]]]:
    member = archive.extractfile(name)
    if member is None:
        raise FileNotFoundError(name)
    lines = member.read().decode("utf-8-sig").splitlines()
    return lines[0].split(), [line.split() for line in lines[1:] if line.strip()]


def main() -> None:
    summary = {}
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        for scene in ("Scene01", "Scene02", "Scene06", "Scene18", "Scene20"):
            base = f"{scene}/clone/"
            bh, brows = read_table(archive, base + "bbox.txt")
            bi = {name: bh.index(name) for name in ("frame", "cameraID", "trackID", "number_pixels")}
            area = {
                (int(row[bi["frame"]]), int(row[bi["trackID"]])): int(row[bi["number_pixels"]])
                for row in brows
                if row[bi["cameraID"]] == "0"
            }
            ph, prows = read_table(archive, base + "pose.txt")
            pi = {name: ph.index(name) for name in ("frame", "cameraID", "trackID", "alpha")}
            tracks = defaultdict(list)
            for row in prows:
                if row[pi["cameraID"]] != "0":
                    continue
                frame, track = int(row[pi["frame"]]), int(row[pi["trackID"]])
                if area.get((frame, track), 0) >= MIN_PIXELS:
                    tracks[track].append(float(row[pi["alpha"]]))
            spans = [math.degrees(circular_span(a)) for a in tracks.values() if len(a) >= MIN_FRAMES]
            summary[scene] = {
                "eligible_tracks": len(spans),
                "span_at_least_30_deg": sum(s >= 30 for s in spans),
                "span_at_least_60_deg": sum(s >= 60 for s in spans),
                "median_span_deg": round(sorted(spans)[len(spans) // 2], 2) if spans else None,
                "max_span_deg": round(max(spans), 2) if spans else None,
            }
    result = {
        "source": str(ARCHIVE),
        "conditions": "clone; Camera_0",
        "minimum_visible_pixels_per_frame": MIN_PIXELS,
        "minimum_frames_per_track": MIN_FRAMES,
        "scenes": summary,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
