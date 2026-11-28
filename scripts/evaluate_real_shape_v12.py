"""Scale-free scanner-car diagnostic using the road-selected v12 checkpoints."""

import argparse

import torch

import evaluate_real_shape as evaluation
from fusion_student_v12 import load_student


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    torch.backends.cudnn.allow_tf32 = False
    evaluation.load = lambda stage, source, seed, device: (
        load_student(seed, source).to(device).eval(),
        True,
    )
    for seed in (42, 7, 123):
        for source in ("base", "none", "vkitti", "real"):
            evaluation.score("v12", source, seed, args.split, args.device)


if __name__ == "__main__":
    main()
