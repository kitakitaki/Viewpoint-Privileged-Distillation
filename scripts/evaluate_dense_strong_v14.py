"""Dense native-mask diagnostic on Scene20, an official DA training scene."""

from functools import lru_cache

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from depth_anything_v14 import ROOT, DATA, write, read
from evaluate_fused_refinement import crop_box
from train_strong_prior_v14 import RoadData, load
from train_two_dataset_v3 import centre
from train_mean_offset import MeanOffsetNet

KINDS = ("direct", "studentB", "studentD", "aux_none", "aux_vkitti", "aux_real")


@lru_cache(maxsize=24)
def frame_data(scene, frame):
    root = f"data/vkitti2_selected/{scene}/clone/frames"
    z = (
        np.asarray(
            Image.open(f"{root}/depth/Camera_0/depth_{frame:05d}.png"), dtype="float32"
        )
        / 100
    )
    masks = np.asarray(
        Image.open(f"{root}/instanceSegmentation/Camera_0/instancegt_{frame:05d}.png")
    )
    prior = np.load(DATA / "virtual_frames" / scene / f"{frame:05d}.npy")
    return z, masks, prior


def scores(p, z):
    p, z = np.asarray(p, dtype=np.float64), np.asarray(z, dtype=np.float64)
    return dict(
        absolute_mae_m=float(np.mean(np.abs(p - z))),
        shape_mae_m=float(np.mean(np.abs((p - p.mean()) - (z - z.mean())))),
        mean_distance_error_m=float(abs(p.mean() - z.mean())),
        absrel=float(np.mean(np.abs(p - z) / z)),
    )


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    data = RoadData("test")
    distance = MeanOffsetNet().cuda().eval()
    distance.load_state_dict(
        torch.load(
            ROOT / "strong_prior/shared_distance/best.pt",
            map_location="cpu",
            weights_only=False,
        )["model"]
    )
    summaries = {}
    baseline = []
    flat = []
    for seed in (42, 7, 123):
        models = {kind: load(kind, seed, deployed=True) for kind in KINDS}
        records = {
            f"{kind}_{mode}": []
            for kind in KINDS
            for mode in ("preserve_mean", "shared_distance")
        }
        for x, _, _, indices in DataLoader(data, batch_size=16):
            x = x[:, :5].cuda()
            a = distance(x).cpu().numpy()
            shapes = {kind: model.shape_forward(x) for kind, model in models.items()}
            info = []
            for index in indices.tolist():
                row = data.rows[index]
                z, masks, prior = frame_data(row["scene"], int(row["frame"]))
                mask = masks == int(row["track_id"]) + 1
                valid = mask & (z > 0.1) & (z <= 80)
                if valid.sum() < 1000:
                    info.append(None)
                    continue
                l, t, r, b = crop_box(row)
                x0, y0, x1, y1 = (
                    max(l, 0),
                    max(t, 0),
                    min(r, z.shape[1]),
                    min(b, z.shape[0]),
                )
                native_mask = np.zeros((b - t, r - l), dtype=bool)
                native_mask[y0 - t : y1 - t, x0 - l : x1 - l] = mask[y0:y1, x0:x1]
                yy, xx = np.nonzero(valid)
                meta = dict(
                    scene=row["scene"],
                    frame=row["frame"],
                    object_id=row["track_id"],
                    pixels=int(valid.sum()),
                )
                info.append(
                    dict(
                        meta=meta,
                        mask=native_mask,
                        uv=(yy - t, xx - l),
                        base=prior[valid],
                        truth=z[valid],
                        size=(r - l, b - t),
                    )
                )
                if seed == 42:
                    baseline.append(dict(**meta, **scores(prior[valid], z[valid])))
                    flat.append(
                        dict(
                            **meta,
                            **scores(np.full(valid.sum(), prior[mask].mean()), z[valid]),
                        )
                    )
            for kind in KINDS:
                s = (
                    0.75 * shapes["studentD"] + 0.25 * shapes[kind]
                    if kind.startswith("aux")
                    else shapes[kind]
                )
                residual = (s - centre(x[:, 3] * 80, x[:, 4])).cpu().numpy()
                for j, item in enumerate(info):
                    if item is None:
                        continue
                    patch = np.asarray(
                        Image.fromarray(residual[j]).resize(
                            item["size"], Image.Resampling.BILINEAR
                        )
                    ).copy()
                    patch -= patch[item["mask"]].mean()
                    delta = patch[item["uv"]]
                    for mode in ("preserve_mean", "shared_distance"):
                        value = np.clip(
                            item["base"]
                            + delta
                            + (a[j] if mode == "shared_distance" else 0),
                            0.1,
                            80,
                        )
                        records[f"{kind}_{mode}"].append(
                            dict(**item["meta"], **scores(value, item["truth"]))
                        )
        for name, values in records.items():
            write(
                ROOT / "dense_diagnostic" / f"{name}_seed{seed}_vehicles.json", values
            )
            summary = {
                k: float(np.mean([r[k] for r in values]))
                for k in (
                    "absolute_mae_m",
                    "shape_mae_m",
                    "mean_distance_error_m",
                    "absrel",
                )
            }
            summaries.setdefault(name, []).append(summary)
            print("DENSE_DIAGNOSTIC", seed, name, len(values), summary, flush=True)
    write(ROOT / "dense_diagnostic/DA_vehicles.json", baseline)
    write(ROOT / "dense_diagnostic/flat_car_vehicles.json", flat)
    merged = {
        name: {k: float(np.mean([r[k] for r in values])) for k in values[0]}
        for name, values in summaries.items()
    }
    merged["DA_Base"] = {
        k: float(np.mean([r[k] for r in baseline]))
        for k in ("absolute_mae_m", "shape_mae_m", "mean_distance_error_m", "absrel")
    }
    merged["flat_car"] = {
        k: float(np.mean([r[k] for r in flat]))
        for k in ("absolute_mae_m", "shape_mae_m", "mean_distance_error_m", "absrel")
    }
    write(
        ROOT / "dense_diagnostic/final_analysis.json",
        dict(
            results=merged,
            vehicles=len(baseline),
            frames=len({r["frame"] for r in baseline}),
            valid_pixels=sum(r["pixels"] for r in baseline),
            mask="GT instance mask; at least1000 valid native pixels; same fixed observations for all arms",
            role="in-domain diagnostic; official DA metric training includes Scene20",
            no_GT_scale_alignment=True,
        ),
    )
    print("DENSE_DIAGNOSTIC_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
