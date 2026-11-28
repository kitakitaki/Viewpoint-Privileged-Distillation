"""Two five-input shape students; no angle or camera labels at deployment."""

from pathlib import Path

import torch
from torch import nn

from predict_angle_student_v5 import DeployedStudent

ROOT = Path("runs/realcar_shape_v8")


def candidate_folder(seed, source):
    return ROOT / f"rays_{source}_l0.1_base0.0003_seed{seed}_kdD_norays_initB_view0.05"


def base_folder(seed):
    return Path(f"runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed{seed}_initB_flip")


def load_five_input(folder):
    checkpoint = torch.load(folder / "best.pt", weights_only=False, map_location="cpu")
    weights = dict(checkpoint["model"])
    weights["e0.0.weight"] = weights["e0.0.weight"][:, :5].contiguous()
    model = DeployedStudent()
    model.load_state_dict(weights)
    return model


class FusedStudent(nn.Module):
    def __init__(self, seed, source="real", coefficient=0.25):
        super().__init__()
        self.base = (
            DeployedStudent() if seed is None else load_five_input(base_folder(seed))
        )
        self.extra = (
            None
            if source == "base"
            else (
                DeployedStudent()
                if seed is None
                else load_five_input(candidate_folder(seed, source))
            )
        )
        self.coefficient = coefficient

    def forward(self, x):
        base = self.base(x)
        if self.extra is None:
            return base
        return (1 - self.coefficient) * base + self.coefficient * self.extra(x)


class MetricInputAdapter(nn.Module):
    """Full-frame fusion supplies its depth channel in metres."""

    def __init__(self, seed, source):
        super().__init__()
        self.student = FusedStudent(seed, source)

    def forward(self, raw):
        x = raw.clone()
        x[:, 3] /= 80
        return self.student(x)
