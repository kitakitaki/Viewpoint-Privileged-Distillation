"""Evaluate the predeclared .25 output fusion for height-alignment pilots."""

import argparse
from pathlib import Path

import torch

import evaluate_fusion_v8 as evaluation
from fusion_student_v8 import FusedStudent, base_folder, load_five_input

ROOT = Path("runs/height_aligned_v11")


def load_variant(seed, variant):
    model = FusedStudent(None, source="base" if variant == "base" else "real")
    model.base = load_five_input(base_folder(seed))
    if variant != "base":
        source = variant.split("_")[0]
        subfolder = "raw" if variant == "real_raw" else "level"
        folder = (
            ROOT
            / subfolder
            / (f"rays_{source}_l0.1_base0.0003_seed{seed}_kdD_norays_initB_view0.05")
        )
        model.extra = load_five_input(folder)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["none", "vkitti_level", "real_raw", "real_level"],
    )
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    torch.backends.cudnn.allow_tf32 = False
    evaluation.FusedStudent = load_variant
    evaluation.ROOT = ROOT
    for split in args.splits:
        for seed in args.seeds:
            for variant in args.variants:
                evaluation.score(seed, variant, split, device=args.device)


if __name__ == "__main__":
    main()
