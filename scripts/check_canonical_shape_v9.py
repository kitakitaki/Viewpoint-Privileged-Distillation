"""Verify cached coordinate labels by reconstructing the measured 3D points."""

import csv
import json
from pathlib import Path

import numpy as np

from audit_canonical_geometry_v9 import RUN, camera_points, road_poses, rotation
from audit_realcar_geometry_v7 import cloud
from ray_shape_v8 import read_json


def main():
    data = Path("data/canonical_shape_v9")
    with open("data/manifests/vehicles.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    ids = [0, len(rows) // 2, len(rows) - 1]
    poses = road_poses([rows[i] for i in ids])
    convention = read_json(RUN / "road_geometry_audit.json")["selection"]
    calibration = read_json("runs/realcar_shape_v8/road_metadata.json")["calibrations"]
    coordinates = np.load(data / "road_train_coordinates.npy", mmap_mode="r")
    road_errors = []
    for i in ids:
        row = rows[i]
        pose = poses[(row["scene"], str(int(row["frame"])), str(int(row["track_id"])))]
        xyz, valid = camera_points(row, calibration[row["scene"]]["0"])
        q = np.asarray(coordinates[i]).transpose(1, 2, 0) * pose["length"] / 4.5
        local = np.stack((q[:, :, 2], -q[:, :, 1], q[:, :, 0]), -1)
        if convention["anchor"] == "bottom":
            local[:, :, 1] -= pose["height"] / 2
        translation = np.array([pose[f"camera_space_{a}"] for a in "XYZ"])
        reconstruction = (
            local @ rotation(pose, convention["matrix_order"]).T + translation
        )
        road_errors.append(float(np.abs(reconstruction[valid] - xyz[valid]).max()))
        assert not np.count_nonzero(coordinates[i][:, ~valid])
    geometry = read_json(RUN / "canonical_geometry.json")
    all_rows = [
        r
        for r in read_json(Path(geometry["real_cache"]) / "rows.json")
        if r["split"] == "train"
    ]
    selected = geometry["selected_indices"]["train"]
    real_coordinates = np.load(data / "real_train_coordinates.npy", mmap_mode="r")
    valid_masks = np.load(data / "real_train_valid.npy", mmap_mode="r")
    real_errors = []
    for k in (0, len(selected) // 2, len(selected) - 1):
        i = selected[k]
        row = all_rows[i]
        obj = geometry["objects"][row["car"]]
        world, _ = cloud(row)
        with np.load(row["file"]) as sample:
            original = sample["valid"]
        truth = np.zeros((128, 128, 3))
        truth[original] = world
        basis = np.asarray(obj["basis_left_up_forward"])
        q = np.asarray(real_coordinates[i]).transpose(1, 2, 0) * obj["length"] / 4.5
        reconstructed = (q + np.asarray(obj["center_local"])) @ basis.T + np.asarray(
            obj["world_reference_origin"]
        )
        valid = valid_masks[i]
        real_errors.append(float(np.abs(reconstructed[valid] - truth[valid]).max()))
        assert not np.count_nonzero(real_coordinates[i][:, ~valid])
    assert max(road_errors + real_errors) < 1e-4
    rng = np.random.default_rng(2)
    basis, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    p = rng.normal(size=(30, 3))
    center = rng.normal(size=3)
    length = 4.3
    q = (p - center) @ basis / length
    np.testing.assert_allclose(
        (3.7 * p - 3.7 * center) @ basis / (3.7 * length), q, atol=1e-12
    )
    reflection = np.diag([-1, 1, 1])
    mirrored_basis = reflection @ basis @ reflection
    mirrored = (p @ reflection - center @ reflection) @ mirrored_basis / length
    np.testing.assert_allclose(mirrored, q @ reflection, atol=1e-12)
    result = dict(
        road_max_xyz_reconstruction_error=road_errors,
        real_max_xyz_reconstruction_error=real_errors,
        unknown_common_scale_cancellation=True,
        horizontal_reflection_negates_left_coordinate=True,
        invalid_labels_zero=True,
        front_axis_signs_verified=geometry["front_sign_verified"],
        convention=convention,
    )
    (RUN / "implementation_checks.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
