"""Use the established full-frame metrics for every matched fusion arm."""

import argparse
import json

import torch

import evaluate_aux_angle_v4 as full
from fusion_student_v8 import ROOT, MetricInputAdapter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["frames", "predicted"])
    p.add_argument("--split", default="test")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    folder = ROOT / "full_resolution"
    folder.mkdir(exist_ok=True)
    full.RUN = folder
    models = {
        source: ROOT / "frozen_fusion" / f"{source}_seed42"
        for source in ("base", "none", "real", "vkitti")
    }
    sources = {path: source for source, path in models.items()}
    full.load_model = lambda path: (
        MetricInputAdapter(42, sources[path]).cuda().eval(),
        None,
    )
    result = (
        full.whole_frames(models, args.split)
        if args.stage == "frames"
        else full.predicted_masks(models, args.split)
    )
    (folder / f"{args.stage}_{args.split}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
