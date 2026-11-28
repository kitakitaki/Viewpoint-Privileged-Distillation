"""Reuse the established full-frame metric and fusion implementation for v5."""

import argparse
import json

import torch
from torch import nn

import evaluate_aux_angle_v4 as full
from angle_distill_v5 import RUN, StudentNet, write_json


class MetricInputAdapter(nn.Module):
    """Existing fusion code supplies RGB, depth in metres, and a mask."""

    def __init__(self, folder):
        super().__init__()
        self.student = StudentNet().cuda().eval()
        state = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
        self.student.load_state_dict(state["model"])

    def forward(self, raw):
        x = torch.cat((raw, torch.zeros_like(raw[:, :2])), dim=1)
        x[:, 3] /= 80
        return self.student.shape_forward(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["frames", "predicted"])
    parser.add_argument(
        "--models",
        nargs="+",
        help="Label=student_folder; defaults to the frozen seed-42 comparison",
    )
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    if args.models:
        folders = {
            label: RUN / name
            for label, name in (value.split("=", 1) for value in args.models)
        }
    else:
        selection = json.loads((RUN / "frozen_selection.json").read_text())
        folders = {
            label: RUN / pattern.format(seed=42)
            for label, pattern in selection["models"].items()
        }
    torch.set_num_threads(3)
    full.RUN = RUN
    full.load_model = lambda folder: (MetricInputAdapter(folder).cuda().eval(), None)
    values = (
        full.whole_frames(folders, args.split)
        if args.stage == "frames"
        else full.predicted_masks(folders, args.split)
    )
    write_json(RUN / f"{args.stage}_{args.split}.json", values)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
