"""Check one Virtual KITTI 2 instance PNG against bbox.txt pixel counts."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

from PIL import Image


EXPECTED_MD5 = "c79684c6344e50663587b8da848535e7"
PNG_SUFFIX = "Scene01/clone/frames/instanceSegmentation/Camera_0/instancegt_00000.png"
BBOX_SUFFIX = "Scene01/clone/bbox.txt"


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    mask_tar = root / "vkitti_2.0.3_instanceSegmentation.tar"
    text_tar = root / "vkitti_2.0.3_textgt.tar.gz"
    actual_md5 = md5(mask_tar)
    if actual_md5 != EXPECTED_MD5:
        raise ValueError(f"Instance archive MD5 mismatch: {actual_md5}")

    with tarfile.open(mask_tar, "r:") as archive:
        matches = [member for member in archive if member.name.endswith(PNG_SUFFIX)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {PNG_SUFFIX}; got {len(matches)}")
        source = archive.extractfile(matches[0])
        if source is None:
            raise ValueError("Cannot read instance PNG")
        with Image.open(source) as image:
            image.load()
            pixel_counts = Counter(image.getdata())
            image_mode = image.mode
            image_size = image.size

    with tarfile.open(text_tar, "r:gz") as archive:
        matches = [member for member in archive if member.name.endswith(BBOX_SUFFIX)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {BBOX_SUFFIX}; got {len(matches)}")
        source = archive.extractfile(matches[0])
        if source is None:
            raise ValueError("Cannot read bbox.txt")
        with io.TextIOWrapper(source, encoding="utf-8-sig") as text:
            header = next(text).split()
            boxes = [
                dict(zip(header, fields))
                for fields in (line.split() for line in text)
                if fields and fields[0] == "0" and fields[1] == "0"
            ]

    comparison = []
    for box in boxes:
        track = int(box["trackID"])
        expected = int(box["number_pixels"])
        observed = pixel_counts[track + 1]
        comparison.append({"trackID": track, "bbox_number_pixels": expected, "mask_pixels": observed})
    result = {
        "archive_md5": actual_md5,
        "sample": PNG_SUFFIX,
        "image_mode": image_mode,
        "image_size": image_size,
        "bbox_vehicles": len(boxes),
        "mask_vehicle_ids": len([pixel for pixel in pixel_counts if pixel != 0]),
        "pixel_count_matches": sum(item["bbox_number_pixels"] == item["mask_pixels"] for item in comparison),
        "comparison": comparison,
    }
    output = root / "instance_mask_check.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "comparison"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
