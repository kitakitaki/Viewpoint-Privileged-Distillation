"""Resolve road object-frame conventions from training pixels before caching."""

import csv
import itertools
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from ray_shape_v8 import crop_box, ray_axes, read_json

RUN = Path("runs/canonical_shape_v9")


def road_poses(rows):
    wanted = {(r["scene"], str(int(r["frame"])), str(int(r["track_id"]))) for r in rows}
    result = {}
    with tarfile.open("data/vkitti_2.0.3_textgt.tar.gz") as archive:
        for scene in sorted({r["scene"] for r in rows}):
            source = archive.extractfile(f"{scene}/clone/pose.txt")
            header = source.readline().decode().split()
            for line in source:
                record = dict(zip(header, line.decode().split()))
                key = (scene, record["frame"], record["trackID"])
                if record["cameraID"] == "0" and key in wanted:
                    result[key] = {k: float(v) for k, v in record.items()}
    return result


def rotation(pose, order):
    x, y, z = (pose[f"rotation_camera_space_{a}"] for a in "xyz")
    cx, sx, cy, sy, cz, sz = (
        np.cos(x),
        np.sin(x),
        np.cos(y),
        np.sin(y),
        np.cos(z),
        np.sin(z),
    )
    matrices = {
        "x": np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]),
        "y": np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]),
        "z": np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]),
    }
    result = np.eye(3)
    for axis in order:
        result = result @ matrices[axis]
    return result


def camera_points(row, calibration):
    box = crop_box(row)
    base = Path("data/vkitti2_selected") / row["scene"] / "clone/frames"
    frame = int(row["frame"])
    with Image.open(base / f"depth/Camera_0/depth_{frame:05d}.png") as image:
        z = (
            np.asarray(
                image.crop(box).resize((128, 128), Image.Resampling.NEAREST),
                dtype="float32",
            )
            / 100
        )
    with Image.open(
        base / f"instanceSegmentation/Camera_0/instancegt_{frame:05d}.png"
    ) as image:
        mask = (
            np.asarray(image.crop(box).resize((128, 128), Image.Resampling.NEAREST))
            == int(row["track_id"]) + 1
        )
    valid = mask & (z > 0.1) & (z <= 80)
    rx, ry = ray_axes(box, calibration)
    xx, yy = np.meshgrid(rx, ry)
    points = np.stack((xx * z, yy * z, z), -1)
    return points, valid


def main():
    RUN.mkdir(exist_ok=True)
    with open("data/manifests/vehicles.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    selected = {}
    for row in rows:
        key = (row["scene"], row["track_id"])
        if key not in selected or int(row["visible_pixels"]) > int(
            selected[key]["visible_pixels"]
        ):
            selected[key] = row
    poses = road_poses(list(selected.values()))
    calibrations = read_json("runs/realcar_shape_v8/road_metadata.json")["calibrations"]
    scores = {
        (order, anchor): []
        for order in itertools.permutations("xyz")
        for anchor in ("center", "bottom")
    }
    examples = []
    for row in selected.values():
        pose = poses[(row["scene"], str(int(row["frame"])), str(int(row["track_id"])))]
        points, valid = camera_points(row, calibrations[row["scene"]]["0"])
        translation = np.array([pose[f"camera_space_{a}"] for a in "XYZ"])
        relative = points[valid] - translation
        extent = np.array([pose["length"], pose["height"], pose["width"]])
        for (order, anchor), values in scores.items():
            local = relative @ rotation(pose, order)
            if anchor == "bottom":
                local[:, 1] += pose["height"] / 2
            normalized = local / extent
            outside = np.maximum(abs(normalized) - 0.5, 0)
            values.append(float(np.mean(outside)))
        examples.append(
            dict(
                scene=row["scene"],
                frame=row["frame"],
                track_id=row["track_id"],
                pixels=int(valid.sum()),
            )
        )
    ranking = sorted(
        [
            dict(
                matrix_order="".join(order),
                anchor=anchor,
                mean_normalized_box_violation=float(np.mean(values)),
            )
            for (order, anchor), values in scores.items()
        ],
        key=lambda r: r["mean_normalized_box_violation"],
    )
    result = dict(
        selection=ranking[0],
        all_conventions=ranking,
        training_tracks=len(selected),
        training_observations=examples,
        scope="training data only; no validation/test convention selection",
        canonical_axes="left = rotated local Z; up = negative rotated local Y; forward = rotated local X",
        reference="https://openaccess.thecvf.com/content_CVPR_2019/html/Wang_Normalized_Object_Coordinate_Space_for_Category-Level_6D_Object_Pose_and_CVPR_2019_paper.html",
    )
    (RUN / "road_geometry_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(dict(selection=ranking[:4], training_tracks=len(selected))),
        flush=True,
    )


if __name__ == "__main__":
    main()
