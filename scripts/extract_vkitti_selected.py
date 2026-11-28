"""Extract only the clone/Camera_0 files listed by the fixed frame manifest."""

from __future__ import annotations

import csv
import shutil
import sys
import tarfile
from pathlib import Path


ROOT = Path("data")
TARGET = ROOT / "vkitti2_selected"
MANIFEST = ROOT / "manifests" / "frames.csv"
ARCHIVES = {
    "rgb_path": ROOT / "vkitti_2.0.3_rgb.tar",
    "depth_path": ROOT / "vkitti_2.0.3_depth.tar",
    "mask_path": ROOT / "vkitti_2.0.3_instanceSegmentation.tar",
}


def main() -> None:
    with MANIFEST.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    selected = sys.argv[1:] or list(ARCHIVES)
    for column in selected:
        archive_path = ARCHIVES[column]
        wanted = {row[column] for row in rows}
        found = set()
        with tarfile.open(archive_path) as archive:
            for member in archive:
                if member.name not in wanted:
                    continue
                source = archive.extractfile(member)
                target = TARGET / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                found.add(member.name)
        missing = wanted - found
        if missing:
            raise ValueError(f"{archive_path.name}: missing {len(missing)} listed files")
        print(f"{column}: extracted {len(found)} files")


if __name__ == "__main__":
    main()
