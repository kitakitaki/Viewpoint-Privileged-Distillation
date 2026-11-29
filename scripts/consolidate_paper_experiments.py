"""Score frozen weak-prior models at native pixels for the concise paper tables."""

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from angle_distill_v5 import GeometryData
from cache_v3_priors import crop
from depth_anything_v14 import read, reference_pixels, write
from evaluate_dense_strong_v14 import scores
from evaluate_fused_refinement import crop_box
from fusion_student_v8 import load_five_input
from fusion_student_v12 import load_student

OUT = Path("runs/paper_consolidation")
SEEDS = (42, 7, 123)
KINDS = ("direct", "student0", "student_angle", "real")
KEYS = ("absolute_mae_m", "shape_mae_m")


def models(seed):
    selection = read("runs/angle_distill_v5/frozen_selection.json")["models"]
    result = {
        kind: load_five_input(Path("runs/angle_distill_v5") / selection[source].format(seed=seed))
        for kind, source in zip(KINDS[:3], ("baseline", "plain", "angle"))
    }
    result["real"] = load_student(seed, "real")
    return {k: v.cuda().eval() for k, v in result.items()}


def local_mask(mask, box):
    l, t, r, b = box
    x0, y0, x1, y1 = max(l, 0), max(t, 0), min(r, mask.shape[1]), min(b, mask.shape[0])
    local = np.zeros((b - t, r - l), dtype=bool)
    local[y0-t:y1-t, x0-l:x1-l] = mask[y0:y1, x0:x1]
    return local


def native_residual(shape, coarse_shape, box, mask):
    l, t, r, b = box
    delta = np.asarray(
        Image.fromarray(shape - coarse_shape).resize((r-l, b-t), Image.Resampling.BILINEAR)
    ).copy()
    delta -= delta[mask].mean()
    return delta


@lru_cache(maxsize=8)
def virtual_frame(scene, frame):
    root = Path("data/vkitti2_selected") / scene / "clone/frames"
    truth = np.asarray(Image.open(root / f"depth/Camera_0/depth_{frame:05d}.png"), dtype="float32") / 100
    masks = np.asarray(Image.open(root / f"instanceSegmentation/Camera_0/instancegt_{frame:05d}.png"))
    small = np.load(f"data/depth_baseline_predictions/{scene}/depth_{frame:05d}.npy")
    prior = F.interpolate(torch.from_numpy(small)[None, None], size=truth.shape,
                          mode="bilinear", align_corners=False)[0, 0].numpy()
    return truth, masks, prior


def summarize(records):
    return {key: float(np.mean([r[key] for r in records])) for key in KEYS}


@torch.no_grad()
def dense():
    data = GeometryData("test")
    baseline = []
    for seed in SEEDS:
        nets = models(seed)
        records = defaultdict(list)
        for bi, (x, _, _, indices) in enumerate(DataLoader(data, batch_size=16)):
            x = x[:, :5].cuda()
            shapes = {k: v(x).cpu().numpy() for k, v in nets.items()}
            coarse = x[:, 3] * 80
            mask = x[:, 4]
            coarse_shape = ((coarse - (coarse * mask).sum((1, 2))[:, None, None]
                             / mask.sum((1, 2))[:, None, None]) * mask).cpu().numpy()
            for j, index in enumerate(indices.tolist()):
                row = data.rows[index]
                truth, masks, prior = virtual_frame(row["scene"], int(row["frame"]))
                native_mask = masks == int(row["track_id"]) + 1
                valid = native_mask & (truth > .1) & (truth <= 80)
                if valid.sum() < 1000:
                    continue
                box = crop_box(row)
                local = local_mask(native_mask, box)
                yy, xx = np.nonzero(valid)
                meta = dict(scene=row["scene"], frame=row["frame"],
                            object_id=row["track_id"], pixels=int(valid.sum()))
                if seed == 42:
                    baseline.append(dict(**meta, **scores(prior[valid], truth[valid])))
                for kind in KINDS:
                    delta = native_residual(shapes[kind][j], coarse_shape[j], box, local)
                    prediction = np.clip(prior[valid] + delta[yy-box[1], xx-box[0]], .1, 80)
                    records[kind].append(dict(**meta, **scores(prediction, truth[valid])))
            if bi % 50 == 0:
                print("DENSE", seed, bi, flush=True)
        for kind, values in records.items():
            write(OUT / "weak_dense" / f"{kind}_seed{seed}.json", values)
            print("DENSE_RESULT", seed, kind, summarize(values), flush=True)
        del nets
    write(OUT / "weak_dense/base.json", baseline)


@torch.no_grad()
def kitti():
    rows = read("runs/kitti_confirmation_v13/vehicles.json")
    samples = []
    baseline = []
    for row in rows:
        with np.load(row["file"]) as saved:
            sample = {k: saved[k] for k in saved.files}
        prior = np.load(f"data/depth_anything_v14/kitti/current/{row['frame']}.npy")
        sample["x"][3] = crop(prior, row["box"]) / 80
        uv = reference_pixels(row, sample)
        with np.load(f"data/depth_anything_v14/kitti/masks/{row['frame']}.npz") as saved:
            native = saved[str(row["object_id"])].astype(bool)
        sample.update(uv=uv, local_mask=local_mask(native, row["box"]),
                      raw=prior[uv[:, 1], uv[:, 0]])
        samples.append(sample)
        baseline.append(dict(frame=row["frame"], object_id=row["object_id"],
                             **scores(sample["raw"], sample["point_depth_m"])))
    for seed in SEEDS:
        nets = models(seed)
        records = defaultdict(list)
        for start in range(0, len(rows), 16):
            batch = samples[start:start+16]
            x = torch.from_numpy(np.stack([s["x"] for s in batch])).cuda()
            shapes = {k: v(x).cpu().numpy() for k, v in nets.items()}
            coarse = x[:, 3] * 80
            mask = x[:, 4]
            coarse_shape = ((coarse - (coarse * mask).sum((1, 2))[:, None, None]
                             / mask.sum((1, 2))[:, None, None]) * mask).cpu().numpy()
            for j, sample in enumerate(batch):
                row = rows[start+j]
                q = sample["uv"] - row["box"][:2]
                assert sample["local_mask"][q[:, 1], q[:, 0]].all()
                for kind in KINDS:
                    delta = native_residual(shapes[kind][j], coarse_shape[j],
                                            row["box"], sample["local_mask"])
                    prediction = np.clip(sample["raw"] + delta[q[:, 1], q[:, 0]], .1, 80)
                    records[kind].append(dict(frame=row["frame"], object_id=row["object_id"],
                                              **scores(prediction, sample["point_depth_m"])))
        for kind, values in records.items():
            write(OUT / "weak_kitti" / f"{kind}_seed{seed}.json", values)
            print("KITTI_RESULT", seed, kind, summarize(values), flush=True)
        del nets
    write(OUT / "weak_kitti/base.json", baseline)


def aggregate():
    result = {}
    for split in ("dense", "kitti"):
        folder = OUT / f"weak_{split}"
        result[split] = {"base": summarize(read(folder / "base.json"))}
        for kind in KINDS:
            values = [summarize(read(folder / f"{kind}_seed{s}.json")) for s in SEEDS]
            result[split][kind] = {key: float(np.mean([v[key] for v in values])) for key in KEYS}
    sources = [Path(__file__), Path("runs/angle_distill_v5/frozen_selection.json"),
               Path("runs/kitti_confirmation_v13/vehicles.json")]
    write(OUT / "weak_summary.json", dict(
        results=result, seeds=SEEDS, mean_mode="preserve_mean",
        composition="bilinear residual paste; recenter in native instance mask; clip 0.1--80m",
        dense="Scene20 clone Camera_0; same 3942 GT-mask observations as v14",
        kitti="same 627 observations and fixed native reference pixels as v14; predicted masks",
        selection="frozen checkpoints and coefficient; evaluation only; no model selection",
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    ))
    print("SUMMARY", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("all", "dense", "kitti", "aggregate"), default="all", nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    if args.phase in ("all", "dense"):
        dense()
    if args.phase in ("all", "kitti"):
        kitti()
    if args.phase in ("all", "aggregate"):
        aggregate()
