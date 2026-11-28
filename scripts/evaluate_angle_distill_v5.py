"""Angle-free scoring of v5 students and matched teacher diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from angle_distill_v5 import RUN, GeometryData, StudentNet, write_json
from train_shape_refiner_v2 import GlobalShapeNet
from train_two_dataset_v3 import centre, per_mean


class RightCameraData(Dataset):
    def __init__(self, root=Path("data/vkitti2_right_holdout")):
        root = Path(root)
        rows = json.loads((root / "vehicles.json").read_text())
        self.x = np.load(root / "inputs.npy", mmap_mode="r")
        self.y = np.load(root / "target_shape.npy", mmap_mode="r")
        self.v = np.load(root / "valid.npy", mmap_mode="r")
        self.indices = np.flatnonzero(self.v.reshape(len(self.v), -1).sum(1) > 0)
        self.rows = [rows[i] for i in self.indices]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        source_index = self.indices[index]
        return (
            torch.from_numpy(np.array(self.x[source_index])),
            torch.from_numpy(np.array(self.y[source_index])),
            torch.from_numpy(np.array(self.v[source_index], dtype="float32")),
            index,
        )


@torch.no_grad()
def score(folder, split, save_shapes=False):
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    is_student = "kind" in checkpoint
    model = (StudentNet() if is_student else GlobalShapeNet()).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    if split == "right":
        data = RightCameraData()
    elif split == "view15":
        data = RightCameraData("data/vkitti2_view15_holdout")
    elif split == "view15right":
        data = RightCameraData("data/vkitti2_view15right_holdout")
    else:
        data = GeometryData(split)
    rows = []
    cached = (
        np.lib.format.open_memmap(
            folder / f"shape_{split}.npy",
            mode="w+",
            dtype="float32",
            shape=(len(data), 128, 128),
        )
        if save_shapes
        else None
    )
    for x, target, valid, indices in DataLoader(data, batch_size=16):
        x, target, valid = x.cuda(), target.cuda(), valid.cuda()
        if is_student:
            prediction = model.shape_forward(x)
        else:
            if checkpoint["mode"] == "D":
                alphas = torch.tensor(
                    [float(data.rows[i]["alpha_rad"]) for i in indices], device="cuda"
                )
                x[:, 5] = alphas.cos()[:, None, None]
                x[:, 6] = alphas.sin()[:, None, None]
            prediction = model(x, x[:, 4]) + centre(x[:, 3] * 80, x[:, 4])
        error = centre(prediction, valid) - target
        if cached is not None:
            cached[indices.numpy()] = prediction.cpu().numpy()
        mae = per_mean(error.abs(), valid)
        flat = per_mean(target.abs(), valid)
        pair_scores = {}
        for step in [1, 8]:
            mh = valid[:, :, step:] * valid[:, :, :-step]
            mv = valid[:, step:, :] * valid[:, :-step, :]
            values = ((error[:, :, step:] - error[:, :, :-step]).abs() * mh).sum(
                (1, 2)
            ) + ((error[:, step:, :] - error[:, :-step, :]).abs() * mv).sum((1, 2))
            pair_scores[step] = values / (mh.sum((1, 2)) + mv.sum((1, 2))).clamp_min(1)
        for j, i in enumerate(indices.tolist()):
            r = data.rows[i]
            rows.append(
                dict(
                    scene=r["scene"],
                    frame=r["frame"],
                    track_id=r["track_id"],
                    alpha_rad=float(r["alpha_rad"]),
                    shape_mae_m=mae[j].item(),
                    flat_shape_mae_m=flat[j].item(),
                    difference1_mae_m=pair_scores[1][j].item(),
                    difference8_mae_m=pair_scores[8][j].item(),
                )
            )
    summary = dict(
        model=folder.name,
        split=split,
        observations=len(rows),
        tracks=len(set((r["scene"], str(r["track_id"])) for r in rows)),
        checkpoint_epoch=checkpoint["epoch"],
        **{
            key: float(np.mean([r[key] for r in rows]))
            for key in [
                "shape_mae_m",
                "flat_shape_mae_m",
                "difference1_mae_m",
                "difference8_mae_m",
            ]
        },
    )
    write_json(folder / f"eval_{split}.json", summary)
    write_json(folder / f"vehicle_scores_{split}.json", rows)
    if cached is not None:
        cached.flush()
    print(json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--save-shapes", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for name in args.folders:
        folder = RUN / name
        for split in args.splits:
            score(folder, split, args.save_shapes)


if __name__ == "__main__":
    main()
