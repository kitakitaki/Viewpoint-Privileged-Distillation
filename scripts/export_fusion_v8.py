"""Export the .25 fusion with both unused input channels and heads removed."""

import argparse
import json

import torch

from angle_distill_v5 import StudentNet
from fusion_student_v8 import ROOT, FusedStudent, base_folder, candidate_folder


@torch.no_grad()
def export(seed, source, device):
    torch.manual_seed(91)
    deployed = FusedStudent(seed, source).to(device).eval()
    x = torch.rand(4, 7, 128, 128, device=device)
    x[:, 4] = (x[:, 4] > 0.5).float()
    references = []
    for folder in (base_folder(seed), candidate_folder(seed, source)):
        model = StudentNet().to(device).eval()
        checkpoint = torch.load(
            folder / "best.pt", weights_only=False, map_location="cpu"
        )
        model.load_state_dict(checkpoint["model"])
        references.append(model.shape_forward(x))
    reference = 0.75 * references[0] + 0.25 * references[1]
    prediction = deployed(x[:, :5])
    error = float((reference - prediction).abs().max())
    assert error < 1e-4
    folder = ROOT / "frozen_fusion" / f"{source}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "depth_only.pt"
    torch.save(
        dict(
            model=deployed.cpu().state_dict(),
            source=source,
            seed=seed,
            coefficient=0.25,
            input_channels=5,
            inference_inputs=["RGB", "D0/80", "mask"],
        ),
        path,
    )
    saved = torch.load(path, weights_only=False, map_location="cpu")
    loaded = FusedStudent(None, source, saved["coefficient"]).to(device).eval()
    loaded.load_state_dict(saved["model"])
    roundtrip = float((loaded(x[:, :5]) - prediction).abs().max())
    assert roundtrip < 1e-6
    check = dict(
        seed=seed,
        source=source,
        input_channels=5,
        networks=2,
        angle_parameters_removed=True,
        ray_inputs=False,
        training_heads_removed=True,
        max_export_error_m=error,
        max_reload_error_m=roundtrip,
        comparison_device=device,
        trainable_parameters=sum(p.numel() for p in loaded.parameters()),
    )
    (folder / "export_check.json").write_text(
        json.dumps(check, indent=2), encoding="utf-8"
    )
    print(json.dumps(check), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--sources", nargs="+", default=["none", "real", "vkitti"])
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    for seed in args.seeds:
        for source in args.sources:
            export(seed, source, args.device)
