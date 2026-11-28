"""Audit scanner car clouds, capture elevation and an unsigned vehicle axis."""

import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RUN = Path("runs/realcar_transfer_v7/geometry_audit")


def author_metadata():
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile("data/3drealcar_sample/annotation200.xlsx") as archive:
        strings = [
            "".join(t.text or "" for t in s.findall(".//m:t", ns))
            for s in ET.fromstring(archive.read("xl/sharedStrings.xml")).findall(
                "m:si", ns
            )
        ]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sheet.findall("m:sheetData/m:row", ns):
            cells = {}
            for cell in row.findall("m:c", ns):
                value = cell.find("m:v", ns)
                value = value.text if value is not None else ""
                if cell.get("t") == "s":
                    value = strings[int(value)]
                if value:
                    cells[re.sub(r"\d", "", cell.get("r"))] = value
            if cells:
                rows.append(cells)
    assert rows[0]["B"] == "数据文件夹名称"
    columns = dict(
        A="number",
        B="folder",
        C="brand",
        D="model",
        E="lighting",
        F="type",
        G="color",
        I="capture_laps",
    )
    records = [
        {v: row.get(k) for k, v in columns.items()} for row in rows[1:] if row.get("B")
    ]
    numbered = [r for r in records if r["number"]]
    assert sorted(int(r["number"]) for r in numbered) == list(range(1, 201))
    (RUN / "author_vehicle_metadata.json").write_text(
        json.dumps(
            dict(
                header=rows[0],
                nonempty_sheet_rows=len(rows),
                numbered_records=len(numbered),
                unnumbered_records=len(records) - len(numbered),
                records=records,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {r["folder"][:19]: r for r in numbered}


def cloud(row):
    rgb = Path(row["rgb_path"])
    meta = json.loads((rgb.parent / f"frame_{row['frame']}.json").read_text())
    pose = np.asarray(meta["cameraPoseARFrame"]).reshape(4, 4)
    k = np.asarray(meta["intrinsics"]).reshape(3, 3).copy()
    k[:2] *= Image.open(rgb).size[0] / 1920
    with np.load(row["file"]) as sample:
        z, valid = sample["z"], sample["valid"]
    yy, xx = np.nonzero(valid)
    depth = z[yy, xx]
    left, top, right, bottom = row["box"]
    u = left + (xx + 0.5) * (right - left) / 128 - 0.5
    v = top + (yy + 0.5) * (bottom - top) / 128 - 0.5
    rays = np.stack(
        ((u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -np.ones_like(u)), 1
    )
    points = rays * depth[:, None]
    world = points @ pose[:3, :3].T + pose[:3, 3]
    return world, pose


def fit(points):
    _, ids = np.unique(np.floor(points / 0.05).astype(int), axis=0, return_index=True)
    points = points[ids]
    ylo, yhi = np.quantile(points[:, 1], [0.15, 0.98])
    body = points[(points[:, 1] > ylo) & (points[:, 1] < yhi)]
    xz = body[:, [0, 2]]
    centre = np.median(xz, axis=0)
    radius = np.linalg.norm(xz - centre, axis=1)
    body = body[radius <= np.quantile(radius, 0.95)]
    xz = body[:, [0, 2]]
    values, vectors = np.linalg.eigh(np.cov(xz.T))
    axis = vectors[:, -1]
    side = np.array([-axis[1], axis[0]])
    lo, hi = np.quantile(xz @ np.stack((axis, side), 1), [0.02, 0.98], axis=0)
    centre = ((lo + hi) / 2) @ np.stack((axis, side))
    return body, centre, axis, hi - lo, values[-1] / values[0]


def main():
    RUN.mkdir(exist_ok=True)
    metadata = author_metadata()
    groups = defaultdict(list)
    for row in json.loads(Path("data/realcar_v7/rows.json").read_text()):
        groups[row["car"]].append(row)
    results, pictures = [], []
    for number, (car, rows) in enumerate(sorted(groups.items())):
        if len(rows) < 4:
            print(number, car, "fewer than four views; no 3D heading estimate", flush=True)
            results.append(dict(index=number, car=car, split=rows[0]["split"], views=len(rows), status="insufficient_views"))
            continue
        clouds, poses = zip(*(cloud(r) for r in rows))
        points, centre, axis, extent, anisotropy = fit(np.concatenate(clouds))
        _, _, even, _, _ = fit(np.concatenate(clouds[::2]))
        _, _, odd, _, _ = fit(np.concatenate(clouds[1::2]))
        disagreement = np.rad2deg(np.arccos(np.clip(abs(even @ odd), 0, 1)))
        positions = np.array([p[:3, 3] for p in poses])
        offset = positions[:, [0, 2]] - centre
        direction = offset / np.linalg.norm(offset, axis=1, keepdims=True)
        pitch = np.arcsin(np.clip([p[1, 2] for p in poses], -1, 1))
        plus = int(np.argmax(direction @ axis - 0.2 * abs(pitch)))
        minus = int(np.argmax(-direction @ axis - 0.2 * abs(pitch)))
        record = dict(
            index=number,
            car=car,
            split=rows[0]["split"],
            views=len(rows),
            unsigned_world_axis=[float(axis[0]), 0.0, float(axis[1])],
            world_center=[
                float(centre[0]),
                float(np.median(points[:, 1])),
                float(centre[1]),
            ],
            horizontal_extent=extent.tolist(),
            anisotropy=float(anisotropy),
            even_odd_axis_disagreement_deg=float(disagreement),
            pitch_quantiles_deg=np.rad2deg(
                np.quantile(pitch, [0, 0.25, 0.5, 0.75, 1])
            ).tolist(),
            plus_frame=rows[plus]["frame"],
            minus_frame=rows[minus]["frame"],
            author=metadata.get(car[:19]),
            front_sign=None,
        )
        results.append(record)
        images = [
            Image.open(rows[j]["rgb_path"])
            .convert("RGB")
            .crop(rows[j]["box"])
            .resize((350, 350))
            for j in (plus, minus)
        ]
        pictures.append((record, images, points, positions))
        print(
            number,
            car,
            "L/W",
            extent.round(2).tolist(),
            "axis split",
            round(disagreement, 1),
            "pitch",
            round(np.rad2deg(np.median(pitch)), 1),
            flush=True,
        )
    (RUN / "vehicle_axes.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for start in range(0, len(pictures), 5):
        current = pictures[start : start + 5]
        fig, axes = plt.subplots(
            len(current), 3, figsize=(11, 3.4 * len(current)), squeeze=False
        )
        for i, (record, images, points, positions) in enumerate(current):
            for j, img in enumerate(images):
                axes[i, j].imshow(img)
                axes[i, j].axis("off")
                axes[i, j].set_title(
                    f"#{record['index']} {'+' if j==0 else '-'} axis view"
                )
            ax = axes[i, 2]
            ax.scatter(
                points[::3, 0], points[::3, 2], s=1, c=points[::3, 1], cmap="viridis"
            )
            ax.scatter(positions[:, 0], positions[:, 2], s=5, color="gray")
            c = np.array(record["world_center"])[[0, 2]]
            a = np.array(record["unsigned_world_axis"])[[0, 2]]
            ax.arrow(*c, *(a * 2), width=0.025, color="red", length_includes_head=True)
            ax.set_aspect("equal")
            ax.set_title(
                f"{record['split']}; L/W {record['horizontal_extent'][0]:.1f}/{record['horizontal_extent'][1]:.1f}"
            )
        fig.tight_layout()
        fig.savefig(RUN / f"axis_views_{start//5}.png", dpi=125)
        plt.close(fig)


if __name__ == "__main__":
    main()
