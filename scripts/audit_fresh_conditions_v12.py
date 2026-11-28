"""Verify fresh-condition references and frozen priors without running refiners."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ray_shape_v8 import crop_box, read_json
from train_depth_baseline import DepthNet

ROOT = Path("runs/reprojected_real_v12")


@torch.no_grad()
def audit(condition, path, model):
    rows = read_json(path / "vehicles.json")
    x = np.load(path / "inputs.npy", mmap_mode="r")
    target = np.load(path / "target_shape.npy", mmap_mode="r")
    valid = np.load(path / "valid.npy", mmap_mode="r")
    assert x.shape == (len(rows), 7, 128, 128)
    counts = valid.reshape(len(rows), -1).sum(1)
    mean_error = []
    for i in range(len(rows)):
        assert rows[i]["condition"] == condition and rows[i]["camera"] == 0
        assert np.isfinite(x[i]).all() and np.isfinite(target[i]).all()
        assert (x[i, 5:] == 0).all() and (x[i, 4][valid[i]] == 1).all()
        if counts[i]:
            mean_error.append(abs(float(target[i][valid[i]].mean())))
    assert max(mean_error) < 5e-5
    nonempty = np.flatnonzero(counts)
    selected = nonempty[np.linspace(0, len(nonempty) - 1, 3).round().astype(int)]
    errors = []
    for i in selected:
        row = rows[i]
        scene = path / "Scene20" / condition / "frames"
        frame = int(row["frame"])
        box = crop_box(row)
        rgb = Image.open(scene / f"rgb/Camera_0/rgb_{frame:05d}.jpg").convert("RGB")
        image = (
            np.asarray(
                rgb.resize((640, 192), Image.Resampling.BILINEAR), dtype="float32"
            ).transpose(2, 0, 1)
            / 255
        )
        prior = model(torch.from_numpy(image)[None])[0, 0].numpy()
        saved = np.load(path / "coarse_depth" / f"depth_{frame:05d}.npy")
        assert np.allclose(prior, saved, atol=2e-5)
        z = (
            np.asarray(
                Image.open(scene / f"depth/Camera_0/depth_{frame:05d}.png")
                .crop(box)
                .resize((128, 128), Image.Resampling.NEAREST),
                dtype="float32",
            )
            / 100
        )
        expected = (z - z[valid[i]].mean()) * valid[i]
        np.testing.assert_array_equal(expected, target[i])
        coarse_box = tuple(
            round(v * s) for v, s in zip(box, [640 / rgb.width, 192 / rgb.height] * 2)
        )
        coarse = (
            np.asarray(
                Image.fromarray(saved)
                .crop(coarse_box)
                .resize((128, 128), Image.Resampling.BILINEAR)
            )
            / 80
        )
        np.testing.assert_array_equal(coarse, x[i, 3])
        errors.append(float(abs(prior - saved).max()))
    return dict(
        condition=condition,
        frames=len({r["frame"] for r in rows}),
        raw_observations=len(rows),
        usable_observations=len(nonempty),
        usable_tracks=len({rows[i]["track_id"] for i in nonempty}),
        minimum_valid_pixels=int(counts[nonempty].min()),
        maximum_absolute_target_mean_m=max(mean_error),
        sampled_reference_and_input_crops_exact=True,
        sampled_frozen_prior_max_error_m=max(errors),
        audited_indices=selected.tolist(),
        angle_input_channels_zero=True,
        refiner_scores_computed=False,
    )


def main():
    torch.set_num_threads(2)
    model = DepthNet().eval()
    path = Path("runs/depth_baseline_v1/best.pt")
    model.load_state_dict(
        torch.load(path, weights_only=False, map_location="cpu")["model"]
    )
    results = [
        audit(condition, Path(folder), model)
        for condition, folder in (
            ("30-deg-right", "data/vkitti2_view30right_holdout"),
            ("overcast", "data/vkitti2_overcast_holdout"),
        )
    ]
    result = dict(
        conditions=results,
        frozen_prior_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        refiner_scores_computed=False,
        scope="All cached samples checked for finite values, valid masks and target centering; three reference/prior samples per condition independently reconstructed",
    )
    (ROOT / "fresh_condition_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
