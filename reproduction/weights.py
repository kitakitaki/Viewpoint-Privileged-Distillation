"""Resolve and verify the final inference weights downloaded from Releases."""

import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_weights(directory, prior, seed):
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["prior"] != prior:
        raise ValueError(f"This bundle uses {manifest['prior']}, not {prior}.")
    selected = dict(manifest["models"][str(seed)])
    if "depth_prior" in manifest:
        selected["depth_prior"] = manifest["depth_prior"]
    paths = {}
    for role, name in selected.items():
        path = root / name
        if sha256(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Released checkpoint checksum mismatch: {path}")
        paths[role] = path
    return manifest, paths
