"""Matched three-seed raw-scan and angle-label-removal auxiliary controls."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from revision.common import RUN, DATA, SEEDS, read, write, sha256


class CachedReal(Dataset):
    def __init__(self, prior, raw=False):
        root = DATA / "raw_real" / prior if raw else (
            Path("data/reprojected_real_v12") if prior == "weak" else
            Path("data/depth_anything_v14/real"))
        self.rows = read(root / "rows.json")
        self.indices = list(range(len(self.rows)))
        self.x = np.load(root / "train_x.npy", mmap_mode="r")
        self.z = np.load(root / "train_z.npy", mmap_mode="r")
        self.v = np.load(root / "train_valid.npy", mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return (*(torch.from_numpy(np.array(a[i], dtype="float32"))
                  for a in (self.x, self.z, self.v)), i)


@torch.no_grad()
def prepare_raw():
    from PIL import Image
    from cache_v3_priors import crop
    from depth_anything_v14 import load_depth, infer
    from train_two_dataset_v3 import centre
    geometry = read("runs/canonical_shape_v9/canonical_geometry.json")
    original = [r for r in read("data/realcar_v9/rows.json") if r["split"] == "train"]
    indices = geometry["selected_indices"]["train"]
    angles = {(r["car"], r["frame"]): r["alpha_rad"] for r in
              read("runs/height_aligned_v11/raw/geometric_angles.json")["rows"]}
    x = np.load("data/realcar_v9/train_x.npy", mmap_mode="r")
    z = np.load("data/realcar_v9/train_z.npy", mmap_mode="r")
    valid = np.load("data/canonical_shape_v9/real_train_valid.npy", mmap_mode="r")
    n = len(indices)
    model = load_depth("vitb")
    for prior in ("weak", "da"):
        folder = DATA / "raw_real" / prior
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "complete.json").exists():
            continue
        inputs = np.lib.format.open_memmap(folder / "train_x.npy", mode="w+", dtype="float32", shape=(n, 7, 128, 128))
        target = np.lib.format.open_memmap(folder / "train_z.npy", mode="w+", dtype="float32", shape=(n, 128, 128))
        masks = np.lib.format.open_memmap(folder / "train_valid.npy", mode="w+", dtype="float32", shape=(n, 128, 128))
        rows = []
        for j, i in enumerate(indices):
            row = original[i]
            inputs[j] = x[i]
            if prior == "da":
                predicted = infer(model, row["rgb_path"])
                inputs[j, 3] = crop(predicted, row["box"]) / 80
            inputs[j, 5:] = 0
            masks[j] = valid[i]
            length = geometry["objects"][row["car"]]["length"]
            target[j] = 4.5 / length * centre(torch.from_numpy(np.array(z[i]))[None],
                                    torch.from_numpy(np.array(valid[i], dtype="float32"))[None])[0].numpy()
            rows.append(dict(car=row["car"], frame=row["frame"], alpha_rad=angles[row["car"], row["frame"]],
                             original_index=i, input_rgb=row["rgb_path"]))
            if j % 80 == 0:
                print("RAW_REAL", prior, j, n, flush=True)
        inputs.flush(); target.flush(); masks.flush()
        write(folder / "rows.json", rows)
        write(folder / "complete.json", dict(observations=n, cars=len({r["car"] for r in rows}),
             raw_scanner_depth=True, joint_reprojection=False, reference_length=4.5))


def weak(variant, seed):
    import height_aligned_real_v11 as height
    import ray_shape_v8 as recipe
    root = RUN / "weak" / variant
    root.mkdir(parents=True, exist_ok=True)
    marker = root / f"seed{seed}_complete.json"
    if marker.exists():
        return
    data = CachedReal("weak", raw=variant == "raw")
    write(root / "geometric_angles.json", dict(rows=data.rows))
    recipe.RUN, recipe.RoadData = root, height.RoadData
    recipe.RealData = lambda: data
    no_angle = variant == "no_angle"
    result = recipe.train(seed=seed, source="real", strength=.1, epochs=15,
            base_rate=.0003, distill=True, rays=False, initialize="B",
            angle_strength=0 if no_angle else .05, teacher_mode="B" if no_angle else "D")
    write(marker, result)


def strong(variant, seed):
    import train_strong_prior_v14 as recipe
    data = CachedReal("da", raw=variant == "raw")
    output = Path("runs/review_v16/da") if variant == "no_angle" else RUN / "da"
    recipe.train("aux_" + variant, seed, output_root=output,
                 auxiliary_data=data, teacher_mode="B" if variant == "no_angle" else "D",
                 angle_supervision=variant != "no_angle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare-raw", "train"))
    parser.add_argument("--prior", choices=("weak", "da"))
    parser.add_argument("--variant", choices=("raw", "no_angle"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    if args.stage == "prepare-raw":
        prepare_raw()
    else:
        for seed in args.seeds:
            {"weak": weak, "da": strong}[args.prior](args.variant, seed)
        write(RUN / args.prior / f"{args.variant}_source.json", dict(
            source_hashes={str(p): sha256(p) for p in
                [Path(__file__), Path("scripts/ray_shape_v8.py"), Path("scripts/train_strong_prior_v14.py")]},
            variant=args.variant, seeds=args.seeds, epochs=15,
            selection="Scene18 validation only", new_kitti_for_selection=False,
            no_angle_control="T0 distillation and relative depth; both main/auxiliary angle-label losses removed" if args.variant == "no_angle" else None))


if __name__ == "__main__":
    main()
