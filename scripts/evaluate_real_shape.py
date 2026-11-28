"""Scale-free scanner shape evaluation on unseen real vehicle identities."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from angle_distill_v5 import StudentNet
from fusion_student_v8 import FusedStudent, load_five_input, base_folder
from train_two_dataset_v3 import centre, per_mean


class RealShapeData(Dataset):
    def __init__(self, split):
        root = Path("data/realcar_v9")
        geometry = json.loads(
            Path("runs/canonical_shape_v9/canonical_geometry.json").read_text(
                encoding="utf-8"
            )
        )
        self.rows = [
            r
            for r in json.loads((root / "rows.json").read_text(encoding="utf-8"))
            if r["split"] == split
        ]
        self.indices = geometry["selected_indices"][split]
        self.lengths = geometry["objects"]
        self.x = np.load(root / f"{split}_x.npy", mmap_mode="r")
        self.z = np.load(root / f"{split}_z.npy", mmap_mode="r")
        self.v = np.load(
            Path("data/canonical_shape_v9") / f"real_{split}_valid.npy", mmap_mode="r"
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        row = self.rows[index]
        return tuple(
            torch.from_numpy(np.array(a, dtype="float32"))
            for a in (self.x[index], self.z[index], self.v[index])
        ) + (float(self.lengths[row["car"]]["length"]), i)


def load(stage, source, seed, device):
    if source == "base":
        return load_five_input(base_folder(seed)).to(device).eval(), True
    if stage == "v8":
        return FusedStudent(seed, source).to(device).eval(), True
    if stage == "v9":
        folder = Path(f"runs/canonical_shape_v9/canonical_{source}_l0.1_seed{seed}")
        model = StudentNet()
    else:
        from pretrained_geometry_residual_v10 import GeometryResidual

        folder = Path(f"runs/pretrained_geometry_v10/residual_{source}_l0.1_seed{seed}")
        model = GeometryResidual(seed)
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=False)["model"]
    )
    return model.to(device).eval(), False


@torch.no_grad()
def score(stage, source, seed, split, device):
    data = RealShapeData(split)
    model, five = load(stage, source, seed, device)
    records = []
    for x, z, v, lengths, ids in DataLoader(data, batch_size=16):
        x, z, v = x.to(device), z.to(device), v.to(device)
        prediction = model(x[:, :5]) if five else model.shape_forward(x)
        pred, gt = centre(prediction, v), centre(z, v)
        pred = pred / per_mean(pred.square(), v).sqrt().clamp_min(1e-6)[:, None, None]
        gt = gt / per_mean(gt.square(), v).sqrt().clamp_min(1e-6)[:, None, None]
        error = per_mean((pred - gt).abs(), v)
        correlation = per_mean(pred * gt, v)
        pairs, correct = torch.zeros(len(x), device=device), torch.zeros(
            len(x), device=device
        )
        threshold = (0.01 * lengths.to(device, dtype=torch.float32))[:, None, None]
        for axis in (-1, -2):
            if axis == -1:
                dp = prediction[:, :, 8:] - prediction[:, :, :-8]
                dz = z[:, :, 8:] - z[:, :, :-8]
                valid = v[:, :, 8:] * v[:, :, :-8]
            else:
                dp = prediction[:, 8:, :] - prediction[:, :-8, :]
                dz = z[:, 8:, :] - z[:, :-8, :]
                valid = v[:, 8:, :] * v[:, :-8, :]
            selected = valid * (dz.abs() > threshold)
            correct += (
                ((dp * dz > 0).float() + 0.5 * (dp == 0).float()) * selected
            ).sum((1, 2))
            pairs += selected.sum((1, 2))
        for j, index in enumerate(ids.tolist()):
            row = data.rows[data.indices[index]]
            records.append(
                dict(
                    car=row["car"],
                    frame=row["frame"],
                    normalized_shape_mae=error[j].item(),
                    shape_correlation=correlation[j].item(),
                    ordered_pairs=int(pairs[j].item()),
                    ordered_correct=float(correct[j].item()),
                )
            )
    pairs = sum(r["ordered_pairs"] for r in records)
    summary = dict(
        stage=stage,
        source=source,
        seed=seed,
        split=split,
        vehicles=len({r["car"] for r in records}),
        views=len(records),
        normalized_shape_mae=float(
            np.mean([r["normalized_shape_mae"] for r in records])
        ),
        shape_correlation=float(np.mean([r["shape_correlation"] for r in records])),
        depth_order_accuracy=sum(r["ordered_correct"] for r in records) / max(pairs, 1),
        ordered_pairs=pairs,
        depth_order_policy="8-pixel pairs, confident valid pixels, true difference >1% of reconstructed length; ties half credit",
        normalization="prediction and scanner depth independently centered and RMS-normalized on confident pixels",
        selection="diagnostic; weights selected only by road validation",
        device=device,
    )
    root = Path("runs/real_shape_evaluation") / stage
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{source}_seed{seed}_{split}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (root / f"{source}_seed{seed}_{split}_vehicles.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["v8", "v9", "v10"], default="v8")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--sources", nargs="+", default=["base", "none", "real", "vkitti"])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    torch.backends.cudnn.allow_tf32 = False
    for seed in args.seeds:
        for source in args.sources:
            score(args.stage, source, seed, args.split, args.device)
