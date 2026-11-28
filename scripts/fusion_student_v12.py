"""Five-input deployment for the frozen RGB-D reprojection experiment."""

from pathlib import Path

from torch import nn

from fusion_student_v8 import FusedStudent, base_folder, load_five_input

ROOT = Path("runs/reprojected_real_v12")


def candidate_folder(seed, source):
    root = ROOT
    if seed == 42 and source in ("none", "vkitti"):
        root = Path("runs/height_aligned_v11/level")
    return root / f"rays_{source}_l0.1_base0.0003_seed{seed}_kdD_norays_initB_view0.05"


def load_student(seed, source="real"):
    model = FusedStudent(None, "base" if source == "base" else "real")
    model.base = load_five_input(base_folder(seed))
    if source != "base":
        model.extra = load_five_input(candidate_folder(seed, source))
    return model


class MetricInputAdapter(nn.Module):
    """Original-resolution fusion supplies its coarse-depth channel in metres."""

    def __init__(self, seed, source):
        super().__init__()
        self.student = load_student(seed, source)

    def forward(self, raw):
        x = raw.clone()
        x[:, 3] /= 80
        return self.student(x)
