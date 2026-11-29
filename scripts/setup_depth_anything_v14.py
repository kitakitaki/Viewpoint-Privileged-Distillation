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
REVISION = "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"
CHECKSUMS = {
    "vits": "9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb",
    "vitb": "4dad67a7cc10b462bca48e6b8569c762b8eb3c1adada170a3851a6d3ba37bb3e",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=180) as response:
        response.raise_for_status()
        with temporary.open("wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                f.write(chunk)
    temporary.replace(path)
    print("downloaded", path, path.stat().st_size, flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    revision = REVISION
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
    for encoder, record in models.items():
        path = Path(record["path"])
        digest = sha256(path)
        if digest != CHECKSUMS[encoder]:
            raise ValueError(f"Official checkpoint checksum mismatch: {path}")
        record.update(
            bytes=path.stat().st_size,
            sha256=digest,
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
