"""Inventory the HUGSIM authors' public 3DRealCar derivative, without execution."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import requests

OUT = Path("runs/hugsim_asset_audit")


def fetch_source(path):
    url = "https://raw.githubusercontent.com/hyzhou404/HUGSIM/main/" + path
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    target = OUT / "source" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(response.text, encoding="utf-8")
    return dict(path=path, url=url, bytes=len(response.content))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    api = "https://huggingface.co/api/datasets/XDimLab/HUGSIM/tree/main/3DRealCar"
    response = requests.get(api, params=dict(limit=1000), timeout=30)
    response.raise_for_status()
    entries = response.json()
    (OUT / "root_entries.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
    folders = [r["path"] for r in entries if r["type"] == "directory"]
    first = requests.get("https://huggingface.co/api/datasets/XDimLab/HUGSIM/tree/main/" + folders[0], timeout=30)
    first.raise_for_status()
    (OUT / "first_asset_entries.json").write_text(json.dumps(first.json(), indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=3) as pool:
        source = list(pool.map(fetch_source, ["README.md", "eval_render/convert_vehicles.py", "scene/gaussian_model.py"]))
    evidence = dict(repository="https://github.com/hyzhou404/HUGSIM", dataset="https://huggingface.co/datasets/XDimLab/HUGSIM/tree/main/3DRealCar", folders_in_first_page=len(folders), pagination_link=response.headers.get("Link"), first_asset=first.json(), source_files=source, raw_rgbd_mirror_verified=False, role="candidate reconstructed vehicle assets; not yet accepted as measured scanner labels")
    (OUT / "inventory.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
