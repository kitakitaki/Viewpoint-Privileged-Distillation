"""Reuse the checked five-input export on v12's matched model locations."""

import argparse

import torch

import export_fusion_v8 as exporter
from fusion_student_v8 import FusedStudent
from fusion_student_v12 import ROOT, candidate_folder, load_student


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--sources", nargs="+", default=["none", "vkitti", "real"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    exporter.ROOT, exporter.candidate_folder = ROOT, candidate_folder
    exporter.FusedStudent = lambda seed, source, coefficient=0.25: (
        FusedStudent(None, source, coefficient)
        if seed is None
        else load_student(seed, source)
    )
    for seed in args.seeds:
        for source in args.sources:
            exporter.export(seed, source, args.device)


if __name__ == "__main__":
    main()
