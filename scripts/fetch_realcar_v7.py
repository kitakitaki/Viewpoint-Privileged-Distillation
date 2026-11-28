"""Expand passenger-car views from the official HQ200 archive using cached ZIP metadata."""

import argparse
import collections
import json
import random
import re
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RUN = Path("runs/realcar_transfer_v7")
RAW = Path("data/3drealcar_sample")
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=0.7,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
    return LOCAL.session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--views", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    items = sorted(
        json.loads(Path("runs/two_dataset_v3/hq200_members.json").read_text()),
        key=lambda r: r["offset"],
    )
    groups = collections.defaultdict(dict)
    for i, entry in enumerate(items):
        entry["end"] = (
            items[i + 1]["offset"] - 1
            if i + 1 < len(items)
            else entry["offset"]
            + 30
            + len(entry["name"].encode())
            + 65536
            + entry["compressed"]
        )
        match = re.search(r"(?:^|/)(202\d[^/]+)/", entry["name"])
        if match:
            groups[match[1]][Path(entry["name"]).name] = entry
    names = sorted(
        n for n in groups if any(t in n.lower() for t in ("sedan", "suv", "mpv"))
    )
    rng = random.Random(42)
    rng.shuffle(names)
    old = json.loads(Path("runs/two_dataset_v3/realcar_rois.json").read_text())
    val = {r["scene"] for r in old if r["split"] == "val"} & set(names)
    test = {r["scene"] for r in old if r["split"] == "test"} & set(names)
    available = [n for n in names if n not in val | test]
    val.update(available[: 10 - len(val)])
    available = [n for n in available if n not in val]
    test.update(available[: 10 - len(test)])
    rows, selected = [], []
    for car in names:
        files = groups[car]
        stems = sorted(
            p[6:-4]
            for p in files
            if re.fullmatch(r"frame_\d+\.jpg", p)
            and all(
                f"{prefix}_{p[6:-4]}{ext}" in files
                for prefix, ext in [
                    ("frame", ".json"),
                    ("depth", ".png"),
                    ("conf", ".png"),
                ]
            )
        )
        indices = np.unique(
            np.linspace(0, len(stems) - 1, min(args.views, len(stems)), dtype=int)
        )
        for index in indices:
            stem = stems[index]
            rows.append(
                dict(
                    car=car,
                    frame=stem,
                    split="val" if car in val else "test" if car in test else "train",
                    rgb_path=str(RAW / files[f"frame_{stem}.jpg"]["name"]),
                )
            )
            selected.extend(
                files[f"{prefix}_{stem}{ext}"]
                for prefix, ext in [
                    ("frame", ".jpg"),
                    ("frame", ".json"),
                    ("depth", ".png"),
                    ("conf", ".png"),
                ]
            )
    missing = sorted(
        (
            r
            for r in selected
            if not (RAW / r["name"]).exists()
            or (RAW / r["name"]).stat().st_size != r["size"]
        ),
        key=lambda r: r["offset"],
    )
    blocks = []
    for item in missing:
        if (
            blocks
            and item["offset"] - blocks[-1]["end"] < 262144
            and item["end"] - blocks[-1]["start"] < 8 * 1024 * 1024
        ):
            blocks[-1]["items"].append(item)
            blocks[-1]["end"] = item["end"]
        else:
            blocks.append(dict(start=item["offset"], end=item["end"], items=[item]))
    summary = dict(
        vehicles=len(names),
        frames=len(rows),
        split_cars={
            s: len({r["car"] for r in rows if r["split"] == s})
            for s in ("train", "val", "test")
        },
        source="Official HQ200.zip, cached central directory",
        views_per_vehicle=args.views,
        frames_manifest=rows,
    )
    (RUN / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps({k: v for k, v in summary.items() if k != "frames_manifest"}),
        "missing files",
        len(missing),
        "HTTP blocks",
        len(blocks),
        "requested MB",
        round(sum(b["end"] - b["start"] + 1 for b in blocks) / 1e6),
        flush=True,
    )
    url = Path("runs/two_dataset_v3/hq200_url.txt").read_text().strip()

    def download(block):
        start, end = block["start"], block["end"]
        for attempt in range(4):
            response = session().get(
                url,
                headers={
                    "Range": f"bytes={start}-{end + attempt}",
                    "Cache-Control": "no-cache",
                },
                timeout=90,
            )
            response.raise_for_status()
            if response.status_code == 206 and response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-"):
                break
        else:
            raise RuntimeError(
                f"Wrong range for {start}-{end}: "
                f"{response.status_code}, {response.headers.get('Content-Range')}"
            )
        for item in block["items"]:
            offset = item["offset"] - start
            name_size, extra_size = struct.unpack_from(
                "<HH", response.content, offset + 26
            )
            begin = offset + 30 + name_size + extra_size
            compressed = response.content[begin : begin + item["compressed"]]
            decoded = (
                zlib.decompress(compressed, -15) if item["method"] == 8 else compressed
            )
            if len(decoded) != item["size"] or zlib.crc32(decoded) != item["crc"]:
                raise RuntimeError(f"CRC mismatch: {item['name']}")
            target = RAW / item["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(decoded)
        return len(block["items"])

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, count in enumerate(pool.map(download, blocks), 1):
            completed += count
            if i % 100 == 0 or i == len(blocks):
                print(
                    "download",
                    i,
                    "/",
                    len(blocks),
                    "blocks; files",
                    completed,
                    flush=True,
                )
    summary["download_complete"] = True
    (RUN / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
