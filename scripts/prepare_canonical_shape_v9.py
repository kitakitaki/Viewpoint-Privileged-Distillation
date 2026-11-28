"""Cache length-normalized left/up/forward coordinates as train-only labels."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from audit_canonical_geometry_v9 import RUN, camera_points, road_poses, rotation
from audit_realcar_geometry_v7 import cloud, fit
from ray_shape_v8 import read_json

DATA = Path("data/canonical_shape_v9")
REAL = Path("data/realcar_v9")


def road_targets():
    with open("data/manifests/vehicles.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    poses = road_poses(rows)
    convention = read_json(RUN / "road_geometry_audit.json")["selection"]
    calibration = read_json("runs/realcar_shape_v8/road_metadata.json")["calibrations"]
    target = np.lib.format.open_memmap(
        DATA / "road_train_coordinates.npy",
        mode="w+",
        dtype="float32",
        shape=(len(rows), 3, 128, 128),
    )
    for i, row in enumerate(rows):
        pose = poses[(row["scene"], str(int(row["frame"])), str(int(row["track_id"])))]
        points, valid = camera_points(row, calibration[row["scene"]]["0"])
        center = np.array([pose[f"camera_space_{a}"] for a in "XYZ"])
        local = (points - center) @ rotation(pose, convention["matrix_order"])
        if convention["anchor"] == "bottom":
            local[:, :, 1] += pose["height"] / 2
        coordinates = np.stack(
            (local[:, :, 2], -local[:, :, 1], local[:, :, 0]), axis=0
        )
        target[i] = 4.5 / pose["length"] * coordinates * valid[None]
        if (i + 1) % 500 == 0:
            print("road coordinates", i + 1, len(rows), flush=True)
    target.flush()


def real_targets():
    rows = read_json(REAL / "rows.json")
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row["car"]].append(row)
    masks, targets, indices = {}, {}, {}
    for split in ("train", "val", "test"):
        current = [r for r in rows if r["split"] == split]
        masks[split] = np.lib.format.open_memmap(
            DATA / f"real_{split}_valid.npy",
            mode="w+",
            dtype="bool",
            shape=(len(current), 128, 128),
        )
        targets[split] = np.lib.format.open_memmap(
            DATA / f"real_{split}_coordinates.npy",
            mode="w+",
            dtype="float32",
            shape=(len(current), 3, 128, 128),
        )
        masks[split][:] = False
        targets[split][:] = 0
        indices[split] = {(r["car"], r["frame"]): i for i, r in enumerate(current)}
    objects, selected = {}, {s: [] for s in masks}
    for car, current in grouped.items():
        if len(current) < 8:
            objects[car] = dict(eligible=False, views=len(current))
            continue
        clouds = [cloud(r)[0] for r in current]
        points = np.concatenate(clouds)
        _, center, axis, _, _ = fit(points)
        if axis[1] < 0:
            axis = -axis
        left = np.array([axis[1], -axis[0]])
        basis = np.array([[left[0], 0, axis[0]], [0, 1, 0], [left[1], 0, axis[1]]])
        origin = np.array([center[0], 0, center[1]])
        local = (points - origin) @ basis
        floor = float(np.quantile(points[:, 1], 0.02))
        body = (
            (points[:, 1] > floor + 0.08)
            & (abs(local[:, 0]) < 1.75)
            & (abs(local[:, 2]) < 3.5)
        )
        lo, hi = np.quantile(local[body], [0.01, 0.99], axis=0)
        width, height, length = (hi - lo).tolist()
        eligible = bool(1.2 < width < 2.8 and 2.7 < length < 6.5 and 0.6 < height < 2.5)
        object_center = (lo + hi) / 2
        objects[car] = dict(
            eligible=eligible,
            views=len(current),
            width=width,
            height=height,
            length=length,
            world_reference_origin=origin.tolist(),
            basis_left_up_forward=basis.tolist(),
            center_local=object_center.tolist(),
            floor_y=floor,
            first_frame=current[0]["frame"],
            first_rgb=current[0]["rgb_path"],
            forward_sign_policy="axis positive world Z; visually audit every eligible object's axis views before training",
        )
        for row, world in zip(current, clouds):
            with np.load(row["file"]) as sample:
                original = sample["valid"]
            local = (world - origin) @ basis
            keep = (
                (world[:, 1] > floor + 0.08)
                & (local[:, 0] >= lo[0] - 0.1)
                & (local[:, 0] <= hi[0] + 0.1)
                & (local[:, 2] >= lo[2] - 0.1)
                & (local[:, 2] <= hi[2] + 0.1)
            )
            clean = np.zeros_like(original)
            clean[original] = keep
            index = indices[row["split"]][(car, row["frame"])]
            coordinates = np.zeros((128, 128, 3), dtype="float32")
            coordinates[original] = 4.5 / length * (local - object_center)
            targets[row["split"]][index] = coordinates.transpose(2, 0, 1) * clean[None]
            masks[row["split"]][index] = clean
            if (
                eligible
                and clean.sum() >= 256
                and clean.sum() / row["mask_pixels"] >= 0.15
            ):
                selected[row["split"]].append(index)
        print(
            "real coordinates",
            car,
            "eligible",
            eligible,
            "views",
            len(current),
            flush=True,
        )
    for array in list(masks.values()) + list(targets.values()):
        array.flush()
    metadata = dict(
        objects=objects,
        selected_indices=selected,
        real_cache=str(REAL),
        canonical_axes=["left", "up", "forward"],
        reference_length=4.5,
        front_sign_verified=False,
        policy="three coordinates divided by reconstructed length, training labels only; no coordinates or poses at inference",
    )
    (RUN / "canonical_geometry.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("selected", json.dumps({k: len(v) for k, v in selected.items()}), flush=True)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    road_targets()
    real_targets()


if __name__ == "__main__":
    main()
