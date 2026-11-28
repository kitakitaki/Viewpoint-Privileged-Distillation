"""Test scanner PNG decoding hypotheses against independent camera motion."""

import json
from pathlib import Path
import numpy as np
from PIL import Image


def load_frame(folder, stem):
    meta = json.loads((folder / f"frame_{stem}.json").read_text())
    depth = np.array(Image.open(folder / f"depth_{stem}.png"), dtype=np.float64)
    conf = np.array(Image.open(folder / f"conf_{stem}.png"))
    k = np.array(meta["intrinsics"]).reshape(3, 3)
    k[:2] *= depth.shape[1] / 1920
    return depth, conf, k, np.array(meta["cameraPoseARFrame"]).reshape(4, 4)


def check_pair(a, b, divisor, ray=False):
    d, c, k, pose = a
    db, cb, kb, pb = b
    yy, xx = np.mgrid[: d.shape[0], : d.shape[1]]
    rays = np.stack(
        ((xx - k[0, 2]) / k[0, 0], -(yy - k[1, 2]) / k[1, 1], -np.ones_like(d)), -1
    )
    if ray:
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    points = (rays * (d / divisor)[..., None])[c == 2][::8]
    world = points @ pose[:3, :3].T + pose[:3, 3]
    target = (world - pb[:3, 3]) @ pb[:3, :3]
    z = -target[:, 2]
    u = np.rint(kb[0, 0] * target[:, 0] / np.maximum(z, 1e-6) + kb[0, 2]).astype(int)
    v = np.rint(-kb[1, 1] * target[:, 1] / np.maximum(z, 1e-6) + kb[1, 2]).astype(int)
    valid = (z > 0) & (u >= 0) & (v >= 0) & (u < db.shape[1]) & (v < db.shape[0])
    u, v, z, target = u[valid], v[valid], z[valid], target[valid]
    high = cb[v, u] == 2
    observed = db[v, u] / divisor
    expected = np.linalg.norm(target, axis=1) if ray else z
    rel = np.abs(expected - observed) / np.maximum(observed, 1e-6)
    return rel[high]


def main():
    summaries = []
    for folder in sorted(Path("data/3drealcar_sample/HQ200").iterdir()):
        stems = [
            x.stem.split("_")[-1]
            for x in sorted(folder.glob("depth_*.png"))
            if (
                folder / x.name.replace("depth_", "frame_").replace(".png", ".json")
            ).exists()
            and (folder / x.name.replace("depth_", "conf_")).exists()
        ]
        if len(stems) < 3:
            continue
        frames = [load_frame(folder, s) for s in stems]
        pairs = [
            (a, b)
            for i, a in enumerate(frames)
            for b in frames[i + 1 :]
            if 0.1 < np.linalg.norm(a[3][:3, 3] - b[3][:3, 3]) < 1.2
            and np.dot(a[3][:3, 2], b[3][:3, 2]) > 0.5
        ]
        results = []
        for divisor in (100.0, 500.0, 1000.0, 2000.0, 65535.0):
            for ray in (False, True):
                values = [check_pair(a, b, divisor, ray) for a, b in pairs]
                values = np.concatenate(values) if values else np.array([])
                results.append(
                    dict(
                        divisor=divisor,
                        representation="ray" if ray else "Z",
                        comparisons=len(values),
                        median_relative_reprojection_error=(
                            float(np.median(values)) if len(values) else None
                        ),
                    )
                )
        d, c, _, _ = frames[0]
        summaries.append(
            dict(
                vehicle=folder.name,
                frames=len(frames),
                pairs=len(pairs),
                depth_dtype="uint16",
                depth_shape=list(d.shape),
                raw_percentiles=np.percentile(d, [0, 25, 50, 75, 100]).tolist(),
                confidence_values=np.unique(c).tolist(),
                hypotheses=results,
            )
        )
    out = Path("runs/two_dataset_v3/depth_audit.json")
    out.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
