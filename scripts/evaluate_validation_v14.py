"""CPU validation reporting for completed seeds; no test access or selection."""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from depth_anything_v14 import ROOT, write
from train_strong_prior_v14 import RoadData, ResidualShapeNet, model_path
from train_two_dataset_v3 import centre, per_mean


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(4)
    kinds = ("direct", "studentB", "studentD", "aux_none", "aux_vkitti", "aux_real")
    models = {}
    for kind in kinds:
        model = ResidualShapeNet().cpu().eval()
        model.load_state_dict(
            torch.load(
                model_path(kind, args.seed) / "best.pt",
                map_location="cpu",
                weights_only=False,
            )["model"]
        )
        models[kind] = model
    values = {kind: [] for kind in kinds}
    values["DA_Base"] = []
    for x, z, v, _ in DataLoader(RoadData("val"), batch_size=16):
        outputs = {kind: model.shape_forward(x) for kind, model in models.items()}
        for kind in kinds:
            s = (
                0.75 * outputs["studentD"] + 0.25 * outputs[kind]
                if kind.startswith("aux")
                else outputs[kind]
            )
            values[kind].extend(
                per_mean((centre(s, v) - centre(z, v)).abs(), v).tolist()
            )
        values["DA_Base"].extend(
            per_mean((centre(x[:, 3] * 80, v) - centre(z, v)).abs(), v).tolist()
        )
    summary = {kind: float(np.mean(rows)) for kind, rows in values.items()}
    write(
        ROOT / f"validation_seed{args.seed}.json",
        dict(
            seed=args.seed,
            shape_mae_m=summary,
            observations=995,
            role="validation reporting only; fixed .25 fusion, no hyperparameter update",
            device="cpu",
        ),
    )
    print("VALIDATION_FUSION", args.seed, summary, flush=True)


if __name__ == "__main__":
    main()
