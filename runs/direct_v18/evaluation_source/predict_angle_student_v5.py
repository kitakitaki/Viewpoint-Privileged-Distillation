"""Export five-channel students and run full-image RGB-only inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from angle_distill_v5 import RUN, StudentNet, write_json
from cache_v3_priors import crop, square
from evaluate_two_dataset_v3 import paste
from train_depth_baseline import DepthNet
from train_mean_offset import MeanOffsetNet
from train_shape_refiner_v2 import GlobalShapeNet
from train_two_dataset_v3 import centre


class DeployedStudent(GlobalShapeNet):
    def __init__(self):
        super().__init__()
        self.e0[0] = nn.Conv2d(5, 24, 3, padding=1)

    def forward(self, x):
        return super().forward(x, x[:, 4]) + centre(x[:, 3] * 80, x[:, 4])

    def shape_forward(self, x):
        return self.forward(x)


@torch.no_grad()
def export(folder):
    # Use FP32 convolution when comparing the five- and seven-channel kernels.
    torch.backends.cudnn.allow_tf32 = False
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    original = StudentNet().cuda().eval()
    original.load_state_dict(state["model"])
    weights = dict(state["model"])
    weights["e0.0.weight"] = weights["e0.0.weight"][:, :5].contiguous()
    deployed = DeployedStudent().cuda().eval()
    deployed.load_state_dict(weights)
    x = torch.rand(4, 7, 128, 128, device="cuda")
    x[:, 4] = (x[:, 4] > 0.5).float()
    x[:, 5:] = 0
    difference = (deployed(x[:, :5]) - original.shape_forward(x)).abs().max().item()
    assert difference < 1e-4
    torch.save(
        dict(
            model=weights, source=folder.name, inference_inputs=["RGB", "D0/80", "mask"]
        ),
        folder / "depth_only.pt",
    )
    write_json(
        folder / "export_check.json",
        dict(
            input_channels=5,
            max_output_difference_m=difference,
            angle_parameters_removed=True,
        ),
    )
    return deployed


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        default="data/vkitti2_selected/Scene20/clone/frames/rgb/Camera_0/rgb_00000.jpg",
    )
    parser.add_argument("--output", default=str(RUN / "rgb_only_demo"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((RUN / "frozen_selection.json").read_text())
    models = {
        label: export(RUN / pattern.format(seed=42))
        for label, pattern in selection["models"].items()
    }
    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    image = torch.from_numpy(rgb.astype("float32").transpose(2, 0, 1) / 255).cuda()
    backbone = DepthNet().cuda().eval()
    backbone.load_state_dict(
        torch.load(
            "runs/depth_baseline_v1/best.pt", map_location="cuda", weights_only=False
        )["model"]
    )
    small = backbone(
        F.interpolate(
            image[None], size=(192, 640), mode="bilinear", align_corners=False
        )
    )
    prior = (
        F.interpolate(small, size=rgb.shape[:2], mode="bilinear", align_corners=False)[
            0, 0
        ]
        .cpu()
        .numpy()
    )
    detector = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    detections = detector([image])[0]
    distance = MeanOffsetNet().cuda().eval()
    distance.load_state_dict(
        torch.load(
            "runs/mean_offset_v1/best.pt", map_location="cuda", weights_only=False
        )["model"]
    )
    outputs = {label: prior.copy() for label in models}
    assigned = {label: np.zeros(rgb.shape[:2], dtype=bool) for label in models}
    vehicles = []
    for i, (label, score) in enumerate(
        zip(detections["labels"].tolist(), detections["scores"].tolist())
    ):
        mask = detections["masks"][i, 0].cpu().numpy() >= 0.5
        if label not in (3, 6, 8) or score < 0.5 or mask.sum() < 1000:
            continue
        box = square(detections["boxes"][i].cpu().tolist())
        rgb_crop = crop(rgb, box).astype("float32") / 255
        prior_crop = crop(prior, box)
        mask_crop = crop(mask.astype("uint8"), box, True).astype("float32")
        raw = torch.from_numpy(
            np.concatenate(
                (rgb_crop.transpose(2, 0, 1), prior_crop[None], mask_crop[None]), 0
            )
        )[None].cuda()
        x = raw.clone()
        x[:, 3] /= 80
        offset = distance(x)
        item = dict(
            rgb=rgb_crop,
            mask=mask_crop,
            prior_depth_m=prior_crop,
            mean_offset_m=offset.item(),
        )
        for name, model in models.items():
            shape = model(x)
            delta = (
                shape - centre(raw[:, 3], raw[:, 4]) + offset[:, None, None]
            ) * raw[:, 4]
            paste(
                outputs[name],
                dict(row=dict(box=box), x=raw[0].cpu(), delta=delta[0].cpu()),
                1.0,
                assigned[name],
            )
            item[f"shape_{name}_m"] = shape[0].cpu().numpy()
        vehicle_id = len(vehicles) + 1
        np.savez_compressed(out / f"vehicle_{vehicle_id:02d}.npz", **item)
        vehicles.append(
            dict(
                id=vehicle_id,
                box=box,
                label=label,
                score=score,
                mean_offset_m=offset.item(),
            )
        )
    np.save(out / "prior_depth_m.npy", prior)
    for name, prediction in outputs.items():
        assert np.array_equal(prediction[~assigned[name]], prior[~assigned[name]])
        np.save(out / f"depth_{name}_m.npy", prediction)
    write_json(
        out / "inference.json",
        dict(
            image=args.image,
            vehicles=vehicles,
            angle_input=False,
            angle_network=False,
            ground_truth_read=False,
            input_channels=5,
        ),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("RGB", rgb), ("Prior depth", prior)] + list(outputs.items())
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.5 * len(panels)))
    for ax, (title, array) in zip(axes, panels):
        ax.imshow(
            array, **({} if title == "RGB" else dict(cmap="magma", vmin=0, vmax=80))
        )
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "whole_frame.png", dpi=160)


if __name__ == "__main__":
    main()
