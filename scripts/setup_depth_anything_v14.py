"""Download official metric-depth code and weights with provenance recorded."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import zipfile

import requests

ROOT = Path("runs/depth_anything_v14")
VENDOR = Path("third_party/depth_anything_v2")
WEIGHTS = Path("data/pretrained/depth_anything_v2")


def download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with path.open("wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)
    print("downloaded", path, path.stat().st_size, flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    revision = requests.get(
        "https://api.github.com/repos/DepthAnything/Depth-Anything-V2/commits/main",
        timeout=60,
    ).json()["sha"]
    VENDOR.mkdir(parents=True, exist_ok=True)
    if not (VENDOR / "metric_depth/depth_anything_v2/dpt.py").exists():
        response = requests.get(
            f"https://codeload.github.com/DepthAnything/Depth-Anything-V2/zip/{revision}",
            timeout=180,
        )
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for entry in archive.infolist():
                relative = Path(*Path(entry.filename).parts[1:])
                if entry.is_dir() or not relative.parts:
                    continue
                if relative.parts[0] == "metric_depth" or relative.name in (
                    "LICENSE",
                    "README.md",
                ):
                    target = VENDOR / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(entry))
    models = {}
    for size, encoder in (("Small", "vits"), ("Base", "vitb")):
        name = f"depth_anything_v2_metric_vkitti_{encoder}.pth"
        models[encoder] = dict(
            url=f"https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-{size}/resolve/main/{name}",
            path=str(WEIGHTS / name),
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda m: download(m["url"], Path(m["path"])), models.values()))
    for record in models.values():
        path = Path(record["path"])
        record.update(
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    split = VENDOR / "metric_depth/dataset/splits/vkitti2/train.txt"
    text = split.read_text()
    provenance = dict(
        repository="https://github.com/DepthAnything/Depth-Anything-V2",
        revision=revision,
        models=models,
        model_type="outdoor metric; output metres; max depth 80m; official input size 518",
        official_training_scene18="Scene18/" in text,
        official_training_scene20="Scene20/" in text,
        virtual_test_role="in-domain reference; official training includes our virtual validation/test scenes",
        primary_external_evaluation="same 627 KITTI car observations as v13; no per-image GT scale or shift fitting",
    )
    (ROOT / "official_sources.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(json.dumps(provenance), flush=True)


if __name__ == "__main__":
    main()
