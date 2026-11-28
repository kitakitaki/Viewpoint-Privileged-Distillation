"""Download an official VKITTI 2 tar with concurrent HTTP byte ranges.

This resumes completed 32 MiB chunks after interruption and checks the
official MD5 once all chunks have arrived.

Example:
    python scripts/download_vkitti_archive.py rgb
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


DATASETS = {
    "rgb": ("vkitti_2.0.3_rgb.tar", 7532472320, "1e00a143a397c2c53aa9720a868fe34a"),
    "depth": ("vkitti_2.0.3_depth.tar", 8145715200, "1d34a96f870fc5d33b482df87844f5e4"),
}
BASE_URL = "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/"
CHUNK = 32 * 1024 * 1024
WORKERS = 12


def fetch(output: Path, url: str, index: int, size: int) -> int:
    start = index * CHUNK
    end = min(size, start + CHUNK) - 1
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise RuntimeError(f"range request returned {response.status}")
                with output.open("r+b") as target:
                    target.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        block = response.read(min(1024 * 1024, remaining))
                        if not block:
                            raise RuntimeError(f"short read for chunk {index}")
                        target.write(block)
                        remaining -= len(block)
            return index
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    kind = sys.argv[1]
    filename, size, expected_md5 = DATASETS[kind]
    output = Path("data") / filename
    state_path = output.with_suffix(".download.json")
    completed = set(json.loads(state_path.read_text())["completed"]) if state_path.exists() else set()
    with output.open("r+b" if output.exists() else "w+b") as target:
        target.truncate(size)
    indices = [i for i in range(math.ceil(size / CHUNK)) if i not in completed]
    print(f"{kind}: {len(completed)} chunks complete, {len(indices)} remaining", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(fetch, output, BASE_URL + filename, i, size) for i in indices]
        for future in as_completed(futures):
            completed.add(future.result())
            state_path.write_text(json.dumps({"completed": sorted(completed)}), encoding="utf-8")
            if len(completed) % 16 == 0:
                print(f"{kind}: {len(completed)}/{math.ceil(size / CHUNK)} chunks", flush=True)
    actual_md5 = md5(output)
    if actual_md5 != expected_md5:
        raise ValueError(f"{kind} MD5 mismatch: {actual_md5} != {expected_md5}")
    print(f"{kind}: complete, MD5 {actual_md5}", flush=True)


if __name__ == "__main__":
    main()
