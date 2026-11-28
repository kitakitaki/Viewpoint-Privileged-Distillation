"""Check the label transformation and display its measured effect."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/height_aligned_v11")


def main():
    rng = np.random.default_rng(11)
    q = rng.normal(size=(200, 3))
    valid = rng.random(200) > 0.2
    up = -0.27
    horizontal = np.sqrt(1 - up * up)
    raw = q[:, 0]
    height = q[:, 1]

    def center(z):
        return z - z[valid].mean()

    aligned = center(raw - up * height) / horizontal
    reconstructed = horizontal * aligned + up * center(height)
    np.testing.assert_allclose(reconstructed[valid], center(raw)[valid], atol=1e-12)
    np.testing.assert_allclose(
        center(raw), center(raw - 0 * height) / np.sqrt(1 - 0**2), atol=1e-12
    )
    for scale in (0.3, 4.1):
        scaled = center(scale * raw - up * (scale * height)) / (scale * horizontal)
        np.testing.assert_allclose(scaled, aligned, atol=1e-12)
    geometry = json.loads(
        Path("runs/canonical_shape_v9/canonical_geometry.json").read_text(
            encoding="utf-8"
        )
    )
    root = Path(geometry["real_cache"])
    rows = [
        r
        for r in json.loads((root / "rows.json").read_text(encoding="utf-8"))
        if r["split"] == "train"
    ]
    x = np.load(root / "train_x.npy", mmap_mode="r")
    z = np.load(root / "train_z.npy", mmap_mode="r")
    v = np.load("data/canonical_shape_v9/real_train_valid.npy", mmap_mode="r")
    xyz = np.load("data/canonical_shape_v9/real_train_coordinates.npy", mmap_mode="r")
    ids = geometry["selected_indices"]["train"]
    ids = [ids[0], ids[8], ids[16]]
    samples = []
    for i in ids:
        row = rows[i]
        obj = geometry["objects"][row["car"]]
        pose = np.asarray(
            json.loads(Path(row["rgb_path"]).with_suffix(".json").read_text())[
                "cameraPoseARFrame"
            ]
        ).reshape(4, 4)
        coeff = -pose[1, 2]
        mask = v[i]
        raw = 4.5 * (z[i] - z[i][mask].mean()) / obj["length"]
        target = raw - coeff * xyz[i, 1]
        target = (target - target[mask].mean()) / np.sqrt(1 - coeff**2)
        samples.append(
            (
                x[i, :3].transpose(1, 2, 0),
                mask,
                raw,
                target,
                float(np.degrees(np.arcsin(abs(coeff)))),
            )
        )
    limit = max(
        float(np.quantile(abs(a[m]), 0.99)) for _, m, r, t, _ in samples for a in (r, t)
    )
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for i, (rgb, mask, raw, target, pitch) in enumerate(samples):
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"RGB; relative tilt {pitch:.1f} deg")
        for j, (title, a) in enumerate(
            (("Raw camera-Z shape", raw), ("Height-aligned target", target)), 1
        ):
            axes[i, j].imshow(
                np.ma.masked_where(~mask, a), cmap="coolwarm", vmin=-limit, vmax=limit
            )
            axes[i, j].set_facecolor("#dddddd")
            axes[i, j].set_title(title)
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"Training labels only; common reference-depth scale +/-{limit:.2f}")
    fig.tight_layout()
    fig.savefig(ROOT / "height_alignment_examples.png", dpi=160)
    result = dict(
        inverse_reconstruction=True,
        horizontal_camera_identity=True,
        common_scale_cancellation=True,
        inference_metadata_required=False,
    )
    (ROOT / "implementation_checks.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
