"""Geometric view labels with visually checked forward-axis signs."""

import json
from pathlib import Path

import numpy as np

from ray_shape_v8 import RUN, read_json
from audit_realcar_geometry_v7 import cloud


def observation_angle(forward_cv, centre_cv):
    yaw = np.arctan2(-forward_cv[2], forward_cv[0])
    bearing = np.arctan2(centre_cv[0], centre_cv[2])
    return float(np.arctan2(np.sin(yaw - bearing), np.cos(yaw - bearing)))


def main():
    geometry = read_json(RUN / "real_geometry.json")
    rows = read_json("data/realcar_v7/rows.json")
    axes = read_json("runs/realcar_transfer_v7/geometry_audit/vehicle_axes.json")
    used = {r["car"] for r in axes if geometry["objects"][r["car"]]["eligible"]}
    # Contact sheets 0..4 were inspected. Their +axis images show the front
    # for every eligible car. The two unreliable/insufficient-cloud cars are
    # excluded by the geometry selection rather than assigned a forward sign.
    verified = {
        r["car"]: dict(
            forward_sign=1,
            sheet=f"axis_views_{(r['index'] - int(r['index'] > 12)) // 5}.png",
            plus_frame=r["plus_frame"],
            minus_frame=r["minus_frame"],
        )
        for r in axes
        if r["car"] in used
    }
    centers = {}
    for car in used:
        current = [r for r in rows if r["car"] == car]
        points = np.concatenate([cloud(r)[0] for r in current])
        obj = geometry["objects"][car]
        axis = np.asarray(obj["axis"])
        side = np.array([-axis[1], axis[0]])
        middle = np.asarray(obj["body_bounds"]).mean(0)
        xz = np.asarray(obj["center_xz"]) + np.stack((axis, side), 1) @ middle
        centers[car] = np.array([xz[0], float(np.quantile(points[:, 1], 0.5)), xz[1]])
    result = []
    for row in rows:
        if row["car"] not in used:
            continue
        obj = geometry["objects"][row["car"]]
        rgb = Path(row["rgb_path"])
        pose = np.asarray(
            read_json(rgb.with_suffix(".json"))["cameraPoseARFrame"]
        ).reshape(4, 4)
        forward_world = np.array([obj["axis"][0], 0, obj["axis"][1]])
        forward_cv = (pose[:3, :3].T @ forward_world) * np.array([1, -1, -1])
        centre_cv = (pose[:3, :3].T @ (centers[row["car"]] - pose[:3, 3])) * np.array(
            [1, -1, -1]
        )
        alpha = observation_angle(forward_cv, centre_cv)
        result.append(
            dict(
                car=row["car"],
                frame=row["frame"],
                split=row["split"],
                alpha_rad=alpha,
                forward_camera_cv=forward_cv.tolist(),
                camera_pitch_deg=float(
                    np.degrees(np.arcsin(np.clip(pose[1, 2], -1, 1)))
                ),
            )
        )
    assert (
        abs(observation_angle(np.array([0, 0, -1]), np.array([0, 0, 5])) - np.pi / 2)
        < 1e-8
    )
    assert (
        abs(observation_angle(np.array([0, 0, 1]), np.array([0, 0, 5])) + np.pi / 2)
        < 1e-8
    )
    payload = dict(
        source="scanner PCA long axis + checked front sign + camera poses; derived labels, not author angle ground truth",
        convention="KITTI alpha = atan2(-forward_camera_Z,forward_camera_X)-atan2(centre_camera_X,centre_camera_Z); x right y down z forward",
        verified_front_signs=verified,
        rows=result,
    )
    (RUN / "geometric_angles.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                cars=len(verified),
                frames=len(result),
                front_alpha_degrees=90,
                rear_alpha_degrees=-90,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
