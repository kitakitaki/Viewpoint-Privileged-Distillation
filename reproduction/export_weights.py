"""Export the paper's final three-seed models as portable inference bundles."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

import torch

from reproduction.weights import sha256


def export(root, output, version):
    sys.path.insert(0, str(root / "scripts"))
    from angle_distill_v5 import StudentNet
    from predict_angle_student_v5 import DeployedStudent
    from train_depth_baseline import DepthNet

    torch.set_num_threads(4)
    torch.manual_seed(42)
    index = json.loads((root / "runs/direct_v18/auxiliary_index.json").read_text(encoding="utf-8"))
    recorded = json.loads((root / "runs/standard_metrics_v21/protocol.json").read_text(encoding="utf-8"))
    hashes = {k.replace("\\", "/"): v for k, v in recorded["checkpoints"].items()}
    paper = root / "runs/standard_metrics_v21/paper_tables.json"
    x = torch.rand(1, 7, 128, 128)
    x[:, 4] = (x[:, 4] > .25).float()
    x[:, 5:] = 0
    output.mkdir(parents=True, exist_ok=True)
    assets = []
    for prior, eta in (("resnet18", .37), ("da", .44)):
        name = f"vpd-{prior}-{version}"
        folder = output / name
        folder.mkdir(exist_ok=True)
        manifest = dict(schema_version=1, release_tag=version, prior=prior,
                        seeds=[42, 7, 123], fusion_weight_real=eta,
                        input_channels=["R", "G", "B", "prior_depth_m/80", "vehicle_mask"],
                        parameterization="centered(raw shape)", shared_distance=False,
                        paper_record_sha256=sha256(paper),
                        weights_license="CC-BY-NC-SA-3.0", models={}, files={})

        def save(source, filename, model_type):
            path = root / source
            digest = sha256(path)
            if source in hashes and digest != hashes[source]:
                raise ValueError(f"Checkpoint differs from the paper record: {source}")
            state = dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
            if model_type == "shape":
                original = StudentNet().eval()
                original.load_state_dict(state)
                state["e0.0.weight"] = state["e0.0.weight"][:, :5].contiguous()
                deployed = DeployedStudent().eval()
                deployed.load_state_dict(state)
                with torch.no_grad():
                    difference = float((original.shape_forward(x) - deployed.shape_forward(x[:, :5])).abs().max())
                if difference > 1e-4:
                    raise ValueError(f"Deployment export changed predictions: {source}: {difference}")
            else:
                deployed = DepthNet(pretrained=False).eval()
                deployed.load_state_dict(state)
                difference = 0.
            destination = folder / filename
            torch.save({"model": state}, destination)
            # Verify the distributable can be loaded without arbitrary pickle objects.
            loaded = torch.load(destination, map_location="cpu", weights_only=True)["model"]
            assert all(torch.equal(value, loaded[key]) for key, value in state.items())
            manifest["files"][filename] = dict(
                sha256=sha256(destination), bytes=destination.stat().st_size,
                original_checkpoint=source, original_sha256=digest,
                input_channels=5 if model_type == "shape" else 3,
                export_max_difference_m=difference)

        for seed in manifest["seeds"]:
            if prior == "resnet18":
                student = f"runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt"
                real = f"runs/reprojected_real_v12/rays_real_l0.1_base0.0003_seed{seed}_kdD_norays_initB_view0.05/best.pt"
            else:
                student = f"runs/direct_v18/da/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt"
                real = index[str(seed)]["real"].replace("\\", "/")
            manifest["models"][str(seed)] = dict(student=f"student_seed{seed}.pt", real=f"real_seed{seed}.pt")
            save(student, f"student_seed{seed}.pt", "shape")
            save(real, f"real_seed{seed}.pt", "shape")
        if prior == "resnet18":
            manifest["depth_prior"] = "depth_prior.pt"
            save("runs/depth_baseline_v1/best.pt", "depth_prior.pt", "depth")
        else:
            manifest["external_prior"] = dict(
                name="Depth Anything V2 Metric VKITTI Base",
                url="https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Base/resolve/main/depth_anything_v2_metric_vkitti_vitb.pth",
                sha256="4dad67a7cc10b462bca48e6b8569c762b8eb3c1adada170a3851a6d3ba37bb3e")
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename in ("MODEL_CARD.md", "WEIGHTS_LICENSE.txt"):
            shutil.copyfile(root / "docs/releases" / filename, folder / filename)
        archive = output / (name + ".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as stream:
            for path in sorted(folder.iterdir()):
                stream.write(path, arcname=f"{name}/{path.name}")
        assets.append(archive)
        print(archive, archive.stat().st_size, sha256(archive), flush=True)
    (output / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in assets), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", default="v1.0.0")
    args = parser.parse_args()
    export(args.root.resolve(), args.output.resolve(), args.version)


if __name__ == "__main__":
    main()
