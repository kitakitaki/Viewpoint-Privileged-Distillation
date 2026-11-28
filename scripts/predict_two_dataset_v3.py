"""RGB-only inference with the frozen v3 models; no GT files are read."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)
from train_depth_baseline import DepthNet
from train_two_dataset_v3 import (
    RUN,
    CENTRES,
    ShapeNet,
    Gate,
    load_angle,
    gate_features,
    common,
)
from cache_v3_priors import crop, square
from evaluate_two_dataset_v3 import paste


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default=str(RUN / "rgb_only_demo"))
    parser.add_argument("--save-intermediates", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.array(Image.open(args.image).convert("RGB"))
    image = torch.from_numpy(rgb.astype("float32").transpose(2, 0, 1) / 255).cuda()
    depth = DepthNet().cuda().eval()
    depth.load_state_dict(
        torch.load("runs/depth_baseline_v1/best.pt", weights_only=False)["model"]
    )
    prior = depth(
        F.interpolate(
            image[None], size=(192, 640), mode="bilinear", align_corners=False
        )
    )
    if args.save_intermediates:
        np.save(out / "depth_native_m.npy", prior[0, 0].cpu().numpy())
    prior = (
        F.interpolate(prior, size=rgb.shape[:2], mode="bilinear", align_corners=False)[
            0, 0
        ]
        .cpu()
        .numpy()
    )
    segment = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    detections = segment([image])[0]
    if args.save_intermediates:
        np.savez_compressed(
            out / "maskrcnn_raw_outputs.npz",
            **{key: value.cpu().numpy() for key, value in detections.items()},
        )
    angle = load_angle()
    shape = ShapeNet().cuda().eval()
    shape.load_state_dict(torch.load(RUN / "C_metric.pt", weights_only=False)["model"])
    gate = Gate().eval()
    gate.load_state_dict(torch.load(RUN / "gate.pt", weights_only=False)["model"])
    captured = {}
    handles = []
    if args.save_intermediates:

        def capture(name):
            def hook(module, inputs, output):
                captured[name] = output.detach().cpu().numpy().copy()

            return hook

        handles = [
            angle.net.fc.register_forward_hook(capture("angle_logits")),
            shape.shape.register_forward_hook(capture("raw_shape_head")),
            shape.offset.register_forward_hook(capture("offset_coefficient")),
        ]
    final = prior.copy()
    assigned = np.zeros(rgb.shape[:2], dtype=bool)
    vehicles = []
    for j, (label, score) in enumerate(
        zip(detections["labels"].tolist(), detections["scores"].tolist())
    ):
        mask = detections["masks"][j, 0].cpu().numpy() >= 0.5
        if label not in (3, 6, 8) or score < 0.5 or mask.sum() < 1000:
            continue
        box = square(detections["boxes"][j].cpu().tolist())
        rgbc = crop(rgb, box).astype("float32") / 255
        mc = crop(mask.astype("uint8"), box, True).astype("float32")
        dc = crop(prior, box)
        x = torch.from_numpy(
            np.concatenate((rgbc.transpose(2, 0, 1), dc[None], mc[None]), 0)
        )[None].cuda()
        u, unc = angle.distribution(x)
        delta = shape(x, u)
        features = gate_features(x, unc, delta, torch.tensor([score], device="cuda"))
        weight = gate(features.cpu())[0, 0].item()
        if args.save_intermediates:
            vehicle_id = len(vehicles) + 1
            probability = torch.softmax(torch.from_numpy(captured["angle_logits"]), 1)[
                0
            ].numpy()
            raw_q = captured["raw_shape_head"][0, 0]
            q = (raw_q - (raw_q * mc).sum() / mc.sum()) * mc
            mean_depth = float((dc * mc).sum() / mc.sum())
            gain = shape.log_gain.exp().item()
            offset_coefficient = float(captured["offset_coefficient"][0, 0])
            model_features = common(x)[0]
            shape_input = torch.cat(
                (model_features, u[:, :, None, None].expand(-1, -1, 128, 128)), 1
            )
            delta_array = delta[0].cpu().numpy()
            np.savez_compressed(
                out / f"vehicle_{vehicle_id:02d}.npz",
                rgb=rgbc,
                mask=mc,
                prior_depth_m=dc,
                mask_probability=detections["masks"][j, 0].cpu().numpy(),
                input_five_channels=x[0].cpu().numpy(),
                shape_input_nine_channels=shape_input[0].cpu().numpy(),
                angle_centres_rad=CENTRES.numpy(),
                angle_logits=captured["angle_logits"][0],
                angle_probabilities=probability,
                angle_vector=u[0].cpu().numpy(),
                uncertainty_features=unc[0].cpu().numpy(),
                raw_shape_head=raw_q,
                centred_shape=q,
                predicted_shape_m=mean_depth * gain * q,
                prior_centred_shape_m=(dc - mean_depth) * mc,
                mean_depth_m=mean_depth,
                shape_gain=gain,
                offset_coefficient=offset_coefficient,
                mean_offset_m=mean_depth * offset_coefficient,
                correction_m=delta_array,
                gate_input=features[0].cpu().numpy(),
                weight=weight,
                weighted_correction_m=weight * delta_array,
                ungated_roi_depth_m=dc + delta_array,
                gated_roi_depth_m=dc + weight * delta_array,
            )
        record = dict(row=dict(box=box), x=x[0].cpu(), delta=delta[0].cpu())
        paste(final, record, weight, assigned)
        vehicles.append(
            dict(
                class_name={3: "car", 6: "bus", 8: "truck"}[label],
                score=score,
                box=detections["boxes"][j].cpu().tolist(),
                alpha_rad=torch.atan2(u[0, 1], u[0, 0]).item(),
                angle_vector=u[0].cpu().tolist(),
                uncertainty_features=unc[0].cpu().tolist(),
                weight=weight,
                **(
                    {
                        "vehicle_id": len(vehicles) + 1,
                        "intermediate_file": f"vehicle_{len(vehicles)+1:02d}.npz",
                    }
                    if args.save_intermediates
                    else {}
                ),
            )
        )
    assert np.array_equal(final[~assigned], prior[~assigned])
    for handle in handles:
        handle.remove()
    np.save(out / "prior_depth_m.npy", prior)
    np.save(out / "refined_depth_m.npy", final)
    (out / "vehicles.json").write_text(
        json.dumps(
            dict(
                image=args.image,
                vehicles=vehicles,
                gt_used=False,
                background_unchanged=True,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("RGB")
    axes[0, 1].imshow(prior, vmin=0, vmax=80, cmap="magma")
    axes[0, 1].set_title("Prior depth (m)")
    axes[1, 0].imshow(final, vmin=0, vmax=80, cmap="magma")
    axes[1, 0].set_title("Gated depth (m)")
    v = max(1.0, np.percentile(np.abs(final - prior), 99))
    axes[1, 1].imshow(final - prior, vmin=-v, vmax=v, cmap="coolwarm")
    axes[1, 1].set_title("Vehicle correction (m)")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "inference.png", dpi=140)
    print(json.dumps(dict(vehicles=len(vehicles), output=str(out), gt_used=False)))


if __name__ == "__main__":
    main()
