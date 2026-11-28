"""Verify only the prior changed in matched road and real training caches."""

from pathlib import Path

import numpy as np

from depth_anything_v14 import ROOT, DATA, read, write


def main():
    checks = {}
    for split in ("train", "val", "test"):
        previous = np.load(f"data/vehicle_rois/{split}_inputs.npy", mmap_mode="r")
        current = np.load(DATA / "road" / f"{split}_x.npy", mmap_mode="r")
        assert current.shape == (len(previous), 7, 128, 128)
        for start in range(0, len(current), 64):
            a, b = previous[start : start + 64], current[start : start + 64]
            assert np.array_equal(a[:, :3], b[:, :3])
            assert np.array_equal(a[:, 4], b[:, 4])
            assert np.isfinite(b).all() and np.count_nonzero(b[:, 5:]) == 0
        checks[split] = dict(
            vehicles=len(current),
            RGB_and_masks_unchanged=True,
            student_angle_inputs_zero=True,
        )
    old = Path("data/reprojected_real_v12")
    new = DATA / "real"
    a, b = (np.load(p / "train_x.npy", mmap_mode="r") for p in (old, new))
    assert len(a) == len(b) == 466
    for start in range(0, len(a), 64):
        x, y = a[start : start + 64], b[start : start + 64]
        assert np.array_equal(x[:, :3], y[:, :3]) and np.array_equal(x[:, 4], y[:, 4])
        assert np.isfinite(y).all() and np.count_nonzero(y[:, 5:]) == 0
    for name in ("z", "valid"):
        assert np.array_equal(
            np.load(old / f"train_{name}.npy", mmap_mode="r"),
            np.load(new / f"train_{name}.npy", mmap_mode="r"),
        )
    rows, old_rows = read(new / "rows.json"), read(old / "rows.json")
    keys = (
        "car",
        "frame",
        "original_index",
        "alpha_rad",
        "road_scene",
        "road_frame",
        "road_track",
    )
    assert [[r[k] for k in keys] for r in rows] == [
        [r[k] for k in keys] for r in old_rows
    ]
    angles = np.array([r["alpha_rad"] for r in rows])
    counts = np.histogram(angles, bins=np.linspace(-np.pi, np.pi, 17))[0]
    assert counts.min() > 0
    write(
        ROOT / "strong_input_checks.json",
        dict(
            verified=True,
            road=checks,
            real=dict(
                cars=len({r["car"] for r in rows}),
                views=466,
                RGB_masks_geometry_angles_order_unchanged=True,
                relative_depth_targets_identical=True,
                angle_bin_counts=counts.tolist(),
            ),
            prior="only input D0 changed to frozen DA-V2 metric Base",
            test_GT_scale_alignment=False,
        ),
    )
    print("STRONG_INPUT_CHECKS_PASSED", checks, counts.tolist(), flush=True)


if __name__ == "__main__":
    main()
