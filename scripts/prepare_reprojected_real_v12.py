"""Render training-car RGB-D at road camera height, preserving view coverage."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from angle_distill_v5 import GeometryData
from audit_canonical_geometry_v9 import road_poses
from cache_v3_priors import crop, square
from ray_shape_v8 import crop_box, read_json
from train_depth_baseline import DepthNet

RUN = Path("runs/reprojected_real_v12")
DATA = Path("data/reprojected_real_v12")


def appearance_cloud(row, x, z, valid, obj):
    """Measured points supervise depth; filled geometry carries RGB only."""
    mask = x[4] > 0.5
    nearest = ndimage.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    filled = z[tuple(nearest)]
    yy, xx = np.nonzero(mask)
    meta = read_json(Path(row["rgb_path"]).with_suffix(".json"))
    pose = np.asarray(meta["cameraPoseARFrame"]).reshape(4, 4)
    k = np.asarray(meta["intrinsics"]).reshape(3, 3).copy()
    with Image.open(row["rgb_path"]) as image:
        k[:2] *= image.width / 1920
    left, top, right, bottom = row["box"]
    u = left + (xx + 0.5) * (right - left) / 128 - 0.5
    v = top + (yy + 0.5) * (bottom - top) / 128 - 0.5
    rays = np.stack(
        ((u - k[0, 2]) / k[0, 0], -(v - k[1, 2]) / k[1, 1], -np.ones_like(u)), 1
    )
    world = (rays * filled[yy, xx, None]) @ pose[:3, :3].T + pose[:3, 3]
    q = (world - np.asarray(obj["world_reference_origin"])) @ np.asarray(
        obj["basis_left_up_forward"]
    ) - np.asarray(obj["center_local"])
    q *= 4.5 / obj["length"]
    return q, x[:3].transpose(1, 2, 0)[mask], valid[mask]


def render(points, colors, confident, camera, box):
    """Nearest-depth point splats, then fill only small sampling holes for GT."""
    projected = points @ np.asarray(camera).T
    uv = projected[:, :2] / projected[:, 2:]
    uv = (uv + 0.5 - np.asarray(box[:2])) * 128 / np.asarray(
        [box[2] - box[0], box[3] - box[1]]
    ) - 0.5
    pixels = np.rint(uv).astype(int)
    entries, sources = [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            p = pixels + [dx, dy]
            keep = (
                (p[:, 0] >= 0)
                & (p[:, 0] < 128)
                & (p[:, 1] >= 0)
                & (p[:, 1] < 128)
                & (points[:, 2] > 0.1)
            )
            entries.append(p[keep, 1] * 128 + p[keep, 0])
            sources.append(np.flatnonzero(keep))
    pixel, source = np.concatenate(entries), np.concatenate(sources)
    order = np.lexsort((points[source, 2], pixel))
    pixel, source = pixel[order], source[order]
    first = np.r_[True, pixel[1:] != pixel[:-1]]
    z = np.zeros(128 * 128, dtype="float32")
    rgb = np.zeros((128 * 128, 3), dtype="float32")
    z[pixel[first]] = points[source[first], 2]
    rgb[pixel[first]] = colors[source[first]]
    # Approximate filled surfaces carry appearance only. Rasterize measured
    # geometry separately so those surfaces cannot erase real supervision.
    measured_pixel, measured_source = (
        pixel[confident[source]],
        source[confident[source]],
    )
    measured_first = np.r_[True, measured_pixel[1:] != measured_pixel[:-1]]
    measured_pixel = measured_pixel[measured_first]
    measured_source = measured_source[measured_first]
    z[measured_pixel] = points[measured_source, 2]
    rgb[measured_pixel] = colors[measured_source]
    trust = np.zeros(128 * 128, dtype=bool)
    trust[measured_pixel] = True
    trust = trust.reshape(128, 128)
    z, rgb = z.reshape(128, 128), rgb.reshape(128, 128, 3)
    measured = z > 0
    distance, nearest = ndimage.distance_transform_edt(~measured, return_indices=True)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(measured, iterations=1))
    valid = mask & (distance <= 2) & trust[tuple(nearest)]
    rgb[mask] = rgb[tuple(nearest[:, mask])]
    z[mask] = z[tuple(nearest[:, mask])]
    return rgb, z, mask, valid


def placement(q, colors, confident, obj, alpha, slot, poses, calibration):
    pose = poses[(slot["scene"], str(int(slot["frame"])), str(int(slot["track_id"])))]
    scale = pose["length"] / 4.5
    local = q[:, [2, 1, 0]] * scale
    local[:, 1] *= -1
    ground_up = (obj["floor_y"] - obj["center_local"][1]) * 4.5 / obj["length"]
    local[:, 1] += ground_up * scale
    center = np.array([pose[f"camera_space_{a}"] for a in "XYZ"])
    bearing = np.arctan2(center[0], center[2])
    c, s = np.cos(alpha + bearing), np.sin(alpha + bearing)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    points = local @ rotation.T + center
    roundtrip = float(abs((points - center) @ rotation - local).max())
    recovered = np.arctan2(-rotation[2, 0], rotation[0, 0]) - bearing
    angle_error = float(abs(np.angle(np.exp(1j * (recovered - alpha)))))
    k = np.asarray(calibration[slot["scene"]]["0"])
    uv = (points @ k.T)[:, :2] / points[:, 2:]
    lo, hi = np.quantile(uv, [0.01, 0.99], axis=0)
    box = square((*lo, *hi))
    rendered, z, mask, v = render(points, colors, confident, k, box)
    scene = Path("data/vkitti2_selected") / slot["scene"] / "clone/frames"
    frame = int(slot["frame"])
    old = (
        np.array(
            Image.open(
                scene / f"instanceSegmentation/Camera_0/instancegt_{frame:05d}.png"
            )
        )
        == int(slot["track_id"]) + 1
    )
    background_z = (
        np.asarray(
            Image.open(scene / f"depth/Camera_0/depth_{frame:05d}.png"), dtype="float32"
        )
        / 100
    )
    old_crop = crop(old.astype("uint8"), box, nearest=True) > 0
    scene_z = crop(background_z, box, nearest=True)
    mask &= (scene_z > 0) & (old_crop | (z < scene_z - 0.03))
    v &= mask
    return pose, box, rendered, z, mask, v, old, scene, frame, roundtrip, angle_error


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--depth-model", choices=["legacy", "dav2-base"], default="legacy"
    )
    parser.add_argument("--run-root", type=Path, default=RUN)
    parser.add_argument("--data-root", type=Path, default=DATA)
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.data_root / "pilot" if args.limit else args.data_root
    out = args.run_root / "pilot" if args.limit else args.run_root
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    geo = read_json("runs/canonical_shape_v9/canonical_geometry.json")
    real_root = Path(geo["real_cache"])
    rows = [r for r in read_json(real_root / "rows.json") if r["split"] == "train"]
    selected = geo["selected_indices"]["train"]
    labels = read_json("runs/height_aligned_v11/level/geometric_angles.json")["rows"]
    angles = {(r["car"], r["frame"]): r["alpha_rad"] for r in labels}
    valid = np.load("data/canonical_shape_v9/real_train_valid.npy", mmap_mode="r")
    real_x = np.load(real_root / "train_x.npy", mmap_mode="r")
    real_z = np.load(real_root / "train_z.npy", mmap_mode="r")
    appearance = {}
    grouped = defaultdict(list)
    for i in selected:
        grouped[rows[i]["car"]].append(i)
    assert len(grouped) == 18
    assert not set(grouped) & {
        r["car"] for r in read_json(real_root / "rows.json") if r["split"] != "train"
    }

    road = GeometryData("train")
    poses = road_poses(road.rows)
    calibration = read_json("runs/realcar_shape_v8/road_metadata.json")["calibrations"]
    nearest_slots = {}
    for row in road.rows:
        p = poses[(row["scene"], str(int(row["frame"])), str(int(row["track_id"])))]
        box = crop_box(row)
        if (
            10 < p["camera_space_Z"] < 45
            and box[0] >= 0
            and box[1] >= 0
            and box[2] < 1242
            and box[3] < 375
        ):
            key = (row["scene"], row["frame"])
            if key not in nearest_slots or p["camera_space_Z"] < nearest_slots[key][0]:
                nearest_slots[key] = (p["camera_space_Z"], row)
    slots = [record[1] for record in nearest_slots.values()]
    rng = np.random.default_rng(1201)
    slots = [slots[i] for i in rng.integers(len(slots), size=len(selected))]
    n = min(args.limit, len(selected)) if args.limit else len(selected)
    arrays = {
        "x": np.lib.format.open_memmap(
            root / "train_x.npy", mode="w+", dtype="float32", shape=(n, 7, 128, 128)
        ),
        "z": np.lib.format.open_memmap(
            root / "train_z.npy", mode="w+", dtype="float32", shape=(n, 128, 128)
        ),
        "valid": np.lib.format.open_memmap(
            root / "train_valid.npy", mode="w+", dtype="bool", shape=(n, 128, 128)
        ),
    }
    if args.depth_model == "dav2-base":
        from depth_anything_v14 import load_depth

        depth = load_depth("vitb")
    else:
        depth = DepthNet().cuda().eval()
        depth.load_state_dict(
            torch.load(
                "runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False
            )["model"]
        )
    manifest, examples = [], []
    max_roundtrip, max_angle_error = 0.0, 0.0
    # Spread the visual pilot across cars and viewpoints; full preparation keeps
    # exactly the raw-real ordering for the matched auxiliary sampler.
    indices = (
        np.linspace(0, len(selected) - 1, n).round().astype(int)
        if args.limit
        else range(n)
    )
    for number, index in enumerate(indices):
        i, slot = selected[index], slots[index]
        row = rows[i]
        alpha = angles[(row["car"], row["frame"])]
        neighbors = sorted(
            grouped[row["car"]],
            key=lambda j: abs(
                np.angle(np.exp(1j * (angles[(row["car"], rows[j]["frame"])] - alpha)))
            ),
        )[:6]
        obj = geo["objects"][row["car"]]
        for j in neighbors:
            if j not in appearance:
                appearance[j] = appearance_cloud(
                    rows[j], real_x[j], real_z[j], valid[j], obj
                )
        q, colors, confident = (
            np.concatenate([appearance[j][k] for j in neighbors]) for k in range(3)
        )
        # Resample heavily occluded placements, preserving every source car/view.
        for attempt in range(20):
            slot = slots[(index + 73 * attempt) % len(slots)]
            (
                pose,
                box,
                rendered,
                z,
                mask,
                v,
                old,
                scene,
                frame,
                inverse_error,
                angle_error,
            ) = placement(q, colors, confident, obj, alpha, slot, poses, calibration)
            if v.sum() >= 256:
                break
        assert v.sum() >= 256, (row["car"], row["frame"], int(v.sum()))
        max_roundtrip = max(max_roundtrip, inverse_error)
        max_angle_error = max(max_angle_error, angle_error)
        background = np.array(
            Image.open(scene / f"rgb/Camera_0/rgb_{frame:05d}.jpg").convert("RGB")
        )
        nearest = ndimage.distance_transform_edt(
            old, return_distances=False, return_indices=True
        )
        background[old] = background[tuple(nearest[:, old])]
        canvas = Image.fromarray(background)
        size = (box[2] - box[0], box[3] - box[1])
        patch = Image.fromarray(np.uint8(np.clip(rendered * 255, 0, 255))).resize(
            size, Image.Resampling.BILINEAR
        )
        overlay = Image.fromarray(np.uint8(mask) * 255).resize(
            size, Image.Resampling.NEAREST
        )
        canvas.paste(patch, box[:2], overlay)
        rgb = np.array(canvas)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255)[
            None
        ].cuda()
        prior = (
            depth.infer_image(np.ascontiguousarray(rgb[:, :, ::-1]), input_size=518)
            if args.depth_model == "dav2-base"
            else (
                F.interpolate(
                    depth(
                        F.interpolate(
                            tensor,
                            size=(192, 640),
                            mode="bilinear",
                            align_corners=False,
                        )
                    ),
                    size=rgb.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
            )
        )
        x = np.zeros((7, 128, 128), dtype="float32")
        x[:3] = crop(rgb, box).transpose(2, 0, 1) / 255
        x[3] = crop(prior, box) / 80
        x[4] = mask
        target = 4.5 / pose["length"] * (z - z[v].mean()) * v
        arrays["x"][number], arrays["z"][number], arrays["valid"][number] = x, target, v
        manifest.append(
            dict(
                car=row["car"],
                frame=row["frame"],
                original_index=int(i),
                alpha_rad=alpha,
                road_scene=slot["scene"],
                road_frame=slot["frame"],
                road_track=slot["track_id"],
                valid_pixels=int(v.sum()),
                mask_pixels=int(mask.sum()),
                height_projection=0.0,
                placement_attempts=attempt + 1,
            )
        )
        if number in (0, n // 3, 2 * n // 3, n - 1):
            examples.append(
                (
                    real_x[i, :3].transpose(1, 2, 0),
                    x[:3].transpose(1, 2, 0),
                    target.copy(),
                    v.copy(),
                    float(np.degrees(alpha)),
                )
            )
        if (number + 1) % 25 == 0:
            print("prepared", number + 1, n, flush=True)
    for a in arrays.values():
        a.flush()
    (root / "rows.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    checks = dict(
        maximum_3d_inverse_error=max_roundtrip,
        maximum_angle_error_rad=max_angle_error,
        training_cars=len(grouped),
        images=n,
        held_out_car_leakage=False,
        inference_uses_renderer=False,
        depth_input="frozen RGB depth network on composite scene; no measured depth input",
    )
    assert max_roundtrip < 1e-10 and max_angle_error < 1e-10
    (out / "geometry_checks.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    fig, axes = plt.subplots(len(examples), 3, figsize=(8, 2.6 * len(examples)))
    for axrow, (raw, aligned, target, v, alpha) in zip(axes, examples):
        axrow[0].imshow(raw)
        axrow[0].set_title(f"Original RGB; alpha {alpha:.0f} deg")
        axrow[1].imshow(aligned)
        axrow[1].set_title("Road-height RGB composite")
        axrow[2].imshow(
            np.ma.masked_where(~v, target), cmap="coolwarm", vmin=-2, vmax=2
        )
        axrow[2].set_title("Relative shape target, +/-2")
        for ax in axrow:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "render_examples.png", dpi=170)
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
