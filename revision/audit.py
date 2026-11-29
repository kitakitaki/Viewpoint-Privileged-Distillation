"""Audit released metric-depth splits and seal a new KITTI cohort before scoring."""

import csv
from datetime import datetime, timezone
import io
import re
from pathlib import Path
import zipfile

import numpy as np

from revision.common import RUN, DATA, read, write, sha256

VENDOR = Path("third_party/depth_anything_v2/metric_depth")


def object_mapping():
    source = RUN / "audit_sources"
    source.mkdir(parents=True, exist_ok=True)
    if not (source / "train_mapping.txt").exists():
        import requests
        url = "https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip"
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            for name in ("mapping/train_mapping.txt", "mapping/train_rand.txt", "readme.txt"):
                (source / Path(name).name).write_bytes(archive.read(name))
        write(source / "source.json", dict(url=url,
              files={name: sha256(source / name) for name in ("train_mapping.txt", "train_rand.txt", "readme.txt")}))
    mapping = [line.split() for line in (source / "train_mapping.txt").read_text().splitlines()]
    order = np.fromstring((source / "train_rand.txt").read_text(), sep=",", dtype=int)
    assert len(mapping) == len(order) == 7481
    return {f"{i:06d}": dict(date=mapping[j-1][0], drive=mapping[j-1][1],
                             raw_frame=int(mapping[j-1][2])) for i, j in enumerate(order)}


def main():
    mapping = object_mapping()
    official_val = VENDOR / "dataset/splits/kitti/val.txt"
    pattern = r"(2011_\d{2}_\d{2}_drive_\d{4}_sync)/image_(\d{2})/data/(\d+)\.png"
    validation = set()
    for line in official_val.read_text().splitlines():
        match = re.search(pattern, line)
        validation.add((match[1], int(match[2]), int(match[3])))
    excluded_drives = {entry[0] for entry in validation}
    old_ids = set(read("runs/kitti_confirmation_v13/protocol.json")["frame_ids"])
    # Exclude the earlier 80-image diagnostic cohort as well.
    earlier = Path("runs/kitti_real_evaluation/protocol.json")
    earlier_ids = set(read(earlier)["frame_ids"]) if earlier.exists() else set()
    for frame, row in mapping.items():
        row.update(frame=frame, exact_validation_overlap=(row["drive"], 2, row["raw_frame"]) in validation,
                   validation_drive_overlap=row["drive"] in excluded_drives)
    candidates = sorted(set(mapping) - old_ids - earlier_ids)
    candidates = [frame for frame in candidates if not mapping[frame]["validation_drive_overlap"]]
    protocol_path = RUN / "kitti/protocol.json"
    if protocol_path.exists():
        ids = read(protocol_path)["frame_ids"]
    else:
        ids = sorted(np.random.default_rng(20261129).choice(candidates, 400, replace=False).tolist())
    assert len(set(ids)) == 400 and set(ids) <= set(candidates)
    write(RUN / "kitti_mapping_audit.json", dict(
        sources={str(p): sha256(p) for p in [official_val, RUN / "audit_sources/train_mapping.txt",
                    RUN / "audit_sources/train_rand.txt"]},
        official_validation_images=len(validation), official_validation_drives=sorted(excluded_drives),
        old_frame_count=len(old_ids),
        old_exact_overlap=sum(mapping[f]["exact_validation_overlap"] for f in old_ids),
        old_drive_overlap=sum(mapping[f]["validation_drive_overlap"] for f in old_ids),
        old_rows=[mapping[f] for f in sorted(old_ids)], new_rows=[mapping[f] for f in ids],
    ))
    if not protocol_path.exists():
        checkpoints = sorted(Path("runs/angle_distill_v5").glob("*/best.pt"))
        checkpoints += sorted(Path("runs/depth_anything_v14/strong_prior").glob("*/best.pt"))
        checkpoints += sorted(Path("runs/reprojected_real_v12").glob("*/best.pt"))
        write(protocol_path, dict(created_utc=datetime.now(timezone.utc).isoformat(),
            frame_ids=ids, selection_seed=20261129, source="KITTI object labeled training images",
            selection="400 uniformly sampled IDs; all published DA metric-validation drives and both previously evaluated KITTI cohorts excluded before downloading images or reading new metrics",
            excluded_official_validation_drives=sorted(excluded_drives),
            no_frame_or_drive_overlap_with_released_metric_validation=True,
            frozen_existing_checkpoints={str(p): sha256(p) for p in checkpoints},
            new_ablation_selection="same 15-epoch recipes and Scene18 selection; no new KITTI metric used for tuning",
            reference="same original Car filters, predicted masks and z-buffered 3D-box laser references",
            seeds=[42, 7, 123], shared_distance=False, fusion=.25,
        ))
    # Check exact frames, rather than only naming the overlapping scenes.
    official_train = VENDOR / "dataset/splits/vkitti2/train.txt"
    released = set()
    for line in official_train.read_text().splitlines():
        match = re.search(r"(Scene\d+/[^/]+)/(?:frames/)?rgb/(Camera_\d+)/rgb_(\d+)\.jpg", line)
        if match:
            released.add((match[1], match[2], int(match[3])))
        else:
            match = re.search(r"(Scene\d+/[^/]+)/(Camera_\d+)/(\d+)\.jpg", line)
            if match:
                released.add((match[1], match[2], int(match[3])))
    with Path("data/manifests/frames.csv").open(newline="", encoding="utf-8") as stream:
        frames = list(csv.DictReader(stream))
    overlaps = {}
    for split in ("train", "val", "test"):
        cohort = [r for r in frames if r["split"] == split]
        keys = [(r["scene"] + "/" + r["condition"], "Camera_" + str(r["camera"]), int(r["frame"])) for r in cohort]
        overlaps[split] = dict(frames=len(keys), exact_overlap=sum(k in released for k in keys))
    write(RUN / "virtual_overlap_audit.json", dict(
        official_training_rows=len(official_train.read_text().splitlines()), parsed_unique_frames=len(released),
        source_sha256=sha256(official_train), overlaps=overlaps,
        interpretation="Scene20 is a held-out scene for our ResNet-18 road training, but a seen-scene diagnostic for the released DA metric prior and refiners on that prior",
    ))
    DATA.mkdir(parents=True, exist_ok=True)
    geometry = read("runs/canonical_shape_v9/canonical_geometry.json")
    labels = read("runs/height_aligned_v11/raw/geometric_angles.json")["rows"]
    histogram = np.histogram([r["alpha_rad"] for r in labels], bins=np.linspace(-np.pi, np.pi, 17))[0]
    a = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    errors, floors = [], []
    for row in read("data/reprojected_real_v12/rows.json"):
        obj = geometry["objects"][row["car"]]
        rng = np.random.default_rng(row["original_index"])
        q = rng.normal(size=(10, 3))
        scale = 1.2
        ground = (obj["floor_y"] - obj["center_local"][1]) * 4.5 / obj["length"]
        actual = q[:, [2, 1, 0]] * scale
        actual[:, 1] *= -1
        actual[:, 1] += ground * scale
        explicit = q @ a.T * scale + [0, ground * scale, 0]
        errors.append(float(abs(actual-explicit).max()))
        floor = np.array([0, ground, 0]) @ a.T * scale + [0, ground * scale, 0]
        floors.append(float(abs(floor[1])))
    write(RUN / "geometry_definition_audit.json", dict(
        canonical_axes=["left", "up", "front"], A=a.tolist(),
        max_axis_and_translation_error=max(errors), max_floor_height_error=max(floors),
        front_sign_verified=geometry["front_sign_verified"],
        front_sign_evidence=geometry["front_sign_evidence"],
        training_cars=len({r["car"] for r in labels}), training_views=len(labels),
        angular_bins=16, angular_counts=histogram.tolist(),
        reference_length_m=4.5,
        length_definition="pooled confidence-2 car-body scan points, common frame; horizontal long-axis 99th minus1st percentiles after ground filtering",
        depth_and_length_share_coordinate_units=True))
    print("AUDIT", {"old_exact": sum(mapping[f]["exact_validation_overlap"] for f in old_ids),
                    "old_drive": sum(mapping[f]["validation_drive_overlap"] for f in old_ids),
                    "new_frames": len(ids), "new_drives": len({mapping[f]["drive"] for f in ids}),
                    "virtual": overlaps}, flush=True)


if __name__ == "__main__":
    main()
