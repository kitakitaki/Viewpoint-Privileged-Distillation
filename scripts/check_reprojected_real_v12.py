"""Check actual auxiliary arrays and their link to measured scanner geometry."""

import hashlib
import json
from pathlib import Path

import numpy as np

from prepare_reprojected_real_v12 import appearance_cloud, render
from ray_shape_v8 import read_json


def main():
    root = Path("data/reprojected_real_v12")
    out = Path("runs/reprojected_real_v12")
    protocol = read_json(out / "protocol.json")
    for path, expected in protocol["source_hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    rows = read_json(root / "rows.json")
    geo = read_json("runs/canonical_shape_v9/canonical_geometry.json")
    original = read_json(Path(geo["real_cache"]) / "rows.json")
    training = [r for r in original if r["split"] == "train"]
    held_out = {r["car"] for r in original if r["split"] != "train"}
    assert len(rows) == 466 and not {r["car"] for r in rows} & held_out
    raw = read_json("runs/height_aligned_v11/raw/geometric_angles.json")["rows"]
    assert [(r["car"], r["frame"], r["alpha_rad"]) for r in rows] == [
        (r["car"], r["frame"], r["alpha_rad"]) for r in raw
    ]
    x = np.load(root / "train_x.npy", mmap_mode="r")
    z = np.load(root / "train_z.npy", mmap_mode="r")
    v = np.load(root / "train_valid.npy", mmap_mode="r")
    means, coverage, valid_counts = [], [], []
    for i in range(len(rows)):
        assert np.isfinite(x[i]).all() and np.isfinite(z[i]).all()
        assert (x[i, 5:] == 0).all()
        assert np.isin(x[i, 4], (0, 1)).all()
        assert x[i, 3].min() >= 0 and x[i, 3].max() <= 1
        assert np.all(x[i, 4][v[i]] == 1) and v[i].sum() >= 256
        means.append(abs(float(z[i][v[i]].mean())))
        coverage.append(float(v[i].sum() / x[i, 4].sum()))
        valid_counts.append(int(v[i].sum()))
    assert max(means) < 1e-5

    cache = Path(geo["real_cache"])
    rx = np.load(cache / "train_x.npy", mmap_mode="r")
    rz = np.load(cache / "train_z.npy", mmap_mode="r")
    rv = np.load("data/canonical_shape_v9/real_train_valid.npy", mmap_mode="r")
    rq = np.load("data/canonical_shape_v9/real_train_coordinates.npy", mmap_mode="r")
    errors = []
    for index in np.linspace(0, 465, 12).round().astype(int):
        i = rows[index]["original_index"]
        row = training[i]
        q, _, measured = appearance_cloud(
            row, rx[i], rz[i], rv[i], geo["objects"][row["car"]]
        )
        reference = rq[i].transpose(1, 2, 0)[rv[i]]
        errors.append(float(abs(q[measured] - reference).max()))
    assert max(errors) < 2e-6

    points = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 4.0], [0.0, 0.0, 5.0]])
    colors = np.eye(3)
    rgb, depth, mask, valid = render(
        points,
        colors,
        np.array([False, True, True]),
        [[20, 0, 64], [0, 20, 64], [0, 0, 1]],
        (0, 0, 128, 128),
    )
    assert valid[64, 64] and mask[64, 64] and depth[64, 64] == 4
    np.testing.assert_allclose(rgb[64, 64], colors[1])
    result = dict(
        training_source_hashes_match=True,
        cars=18,
        images=len(rows),
        held_out_car_leakage=False,
        original_view_order_and_angles_preserved=True,
        maximum_measured_coordinate_discrepancy=max(errors),
        measured_points_override_appearance_fill=True,
        maximum_absolute_valid_target_mean=max(means),
        confident_coverage_quantiles=np.quantile(coverage, [0.1, 0.5, 0.9]).tolist(),
        minimum_valid_pixels=min(valid_counts),
        resampled_placements=sum(r["placement_attempts"] > 1 for r in rows),
        input_channels="RGB,D0/80,mask plus two zero compatibility channels; no angle or target depth input",
    )
    (out / "implementation_checks.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
