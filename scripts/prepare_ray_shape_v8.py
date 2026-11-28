"""Extract object-size references and remove near-ground scanner labels."""

import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_realcar_geometry_v7 import cloud

RUN = Path("runs/realcar_shape_v8")
DATA = Path("data/realcar_shape_v8")


def road_metadata():
    calibrations, lengths = {}, {}
    with tarfile.open("data/vkitti_2.0.3_textgt.tar.gz") as archive:
        for scene in ("Scene01", "Scene02", "Scene06", "Scene18", "Scene20"):
            lines = archive.extractfile(f"{scene}/clone/intrinsic.txt")
            header = lines.readline().decode().split()
            for line in lines:
                row = dict(zip(header, line.decode().split()))
                camera = row["cameraID"]
                if camera not in calibrations.setdefault(scene, {}):
                    fx, fy, cx, cy = (
                        float(row[k]) for k in ("K[0,0]", "K[1,1]", "K[0,2]", "K[1,2]")
                    )
                    calibrations[scene][camera] = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            if scene in ("Scene01", "Scene02", "Scene06"):
                lines = archive.extractfile(f"{scene}/clone/pose.txt")
                header = lines.readline().decode().split()
                for line in lines:
                    row = dict(zip(header, line.decode().split()))
                    if row["cameraID"] == "0":
                        lengths[f"{scene}/{row['trackID']}"] = float(row["length"])
    return dict(calibrations=calibrations, training_vehicle_lengths=lengths)


def main():
    RUN.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    (RUN / "road_metadata.json").write_text(json.dumps(road_metadata(), indent=2))
    rows = json.loads(Path("data/realcar_v7/rows.json").read_text(encoding="utf-8"))
    axes = {
        r["car"]: r
        for r in json.loads(
            Path("runs/realcar_transfer_v7/geometry_audit/vehicle_axes.json").read_text(
                encoding="utf-8"
            )
        )
    }
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["car"]].append(row)
    masks, indices = {}, {}
    for split in ("train", "val", "test"):
        current = [r for r in rows if r["split"] == split]
        masks[split] = np.lib.format.open_memmap(
            DATA / f"{split}_valid.npy",
            mode="w+",
            dtype="bool",
            shape=(len(current), 128, 128),
        )
        masks[split][:] = False
        indices[split] = {(r["car"], r["frame"]): i for i, r in enumerate(current)}
    objects, selected = {}, {s: [] for s in masks}
    for car, current in grouped.items():
        record = axes[car]
        if len(current) < 8:
            objects[car] = dict(
                eligible=False,
                views=len(current),
                reason="fewer than eight usable captures",
            )
            continue
        clouds, poses = zip(*(cloud(row) for row in current))
        points = np.concatenate(clouds)
        axis = np.array(record["unsigned_world_axis"])[[0, 2]]
        side = np.array([-axis[1], axis[0]])
        centre = np.array(record["world_center"])[[0, 2]]
        projection = (points[:, [0, 2]] - centre) @ np.stack((axis, side), 1)
        floor = float(np.quantile(points[:, 1], 0.02))
        body = (
            (points[:, 1] > floor + 0.08)
            & (abs(projection[:, 0]) < 3.5)
            & (abs(projection[:, 1]) < 1.75)
        )
        lo, hi = np.quantile(projection[body], [0.01, 0.99], axis=0)
        length, width = hi - lo
        eligible = bool(2.7 < length < 6.5 and 1.2 < width < 2.8)
        objects[car] = dict(
            eligible=eligible,
            views=len(current),
            length=float(length),
            width=float(width),
            floor_y=floor,
            axis=axis.tolist(),
            center_xz=centre.tolist(),
            body_bounds=[lo.tolist(), hi.tolist()],
        )
        for row, world in zip(current, clouds):
            with np.load(row["file"]) as sample:
                original = sample["valid"]
            local = (world[:, [0, 2]] - centre) @ np.stack((axis, side), 1)
            keep = (
                (world[:, 1] > floor + 0.08)
                & (local[:, 0] >= lo[0] - 0.1)
                & (local[:, 0] <= hi[0] + 0.1)
            )
            keep &= (local[:, 1] >= lo[1] - 0.1) & (local[:, 1] <= hi[1] + 0.1)
            clean = np.zeros_like(original)
            clean[original] = keep
            index = indices[row["split"]][(car, row["frame"])]
            masks[row["split"]][index] = clean
            if (
                eligible
                and clean.sum() >= 256
                and clean.sum() / row["mask_pixels"] >= 0.15
            ):
                selected[row["split"]].append(index)
        print(
            car,
            "L/W",
            round(length, 2),
            round(width, 2),
            "eligible",
            eligible,
            flush=True,
        )
    for value in masks.values():
        value.flush()
    result = dict(
        objects=objects,
        selected_indices=selected,
        reference_length=4.5,
        target="4.5 * centered scanner Z / reconstructed vehicle length; units cancel in Z/length",
        mask_policy="confidence 2, estimated ground height + 0.08, robust 3D body extent; input mask unchanged",
        source="immutable data/realcar_v7 arrays, original scanner camera parameters",
    )
    (RUN / "real_geometry.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print("selected", {s: len(v) for s, v in selected.items()}, flush=True)


if __name__ == "__main__":
    main()
