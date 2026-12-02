"""Known camera rays and length-normalized real-car shape supervision."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from angle_distill_v5 import (
    GeometryData,
    geometry_loss,
    student_evaluate,
    seed_all,
    log,
    load_teacher,
    pair_loss,
)
from train_feature_distill_v5 import capture, affinity_loss
from train_shape_refiner_v2 import GlobalShapeNet
from train_two_dataset_v3 import centre

RUN = Path("runs/realcar_shape_v8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def crop_box(row):
    left, top, right, bottom = (int(row[k]) for k in ("left", "top", "right", "bottom"))
    side = 1.25 * max(right - left + 1, bottom - top + 1)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    return tuple(
        round(v) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    )


def ray_axes(box, calibration):
    left, top, right, bottom = box
    k = np.asarray(calibration)
    u = left + (np.arange(128) + 0.5) * (right - left) / 128 - 0.5
    v = top + (np.arange(128) + 0.5) * (bottom - top) / 128 - 0.5
    return ((u - k[0, 2]) / k[0, 0]).astype("float32"), (
        (v - k[1, 2]) / k[1, 1]
    ).astype("float32")


def put_rays(x, rays):
    x[5] = torch.from_numpy(rays[0])[None].expand(128, 128)
    x[6] = torch.from_numpy(rays[1])[:, None].expand(128, 128)
    return x


class RoadData(Dataset):
    def __init__(self, split="train", relative=False, base=None):
        self.base = base if base is not None else GeometryData(split)
        self.rows = self.base.rows
        self.relative = relative
        meta = read_json(RUN / "road_metadata.json")
        self.lengths = meta["training_vehicle_lengths"]
        self.rays = [
            ray_axes(
                crop_box(r), meta["calibrations"][r["scene"]][str(r.get("camera", 0))]
            )
            for r in self.rows
        ]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        x, z, valid, _ = self.base[index]
        x = put_rays(x, self.rays[index])
        if self.relative:
            row = self.rows[index]
            z = z * (4.5 / self.lengths[f"{row['scene']}/{row['track_id']}"])
        return x, z, valid, index


class RealData(Dataset):
    def __init__(self, split="train"):
        root = Path("data/realcar_v7")
        self.rows = [r for r in read_json(root / "rows.json") if r["split"] == split]
        geometry = read_json(RUN / "real_geometry.json")
        self.indices = geometry["selected_indices"][split]
        self.lengths = geometry["objects"]
        self.x = np.load(root / f"{split}_x.npy", mmap_mode="r")
        self.z = np.load(root / f"{split}_z.npy", mmap_mode="r")
        self.v = np.load(
            Path("data/realcar_shape_v8") / f"{split}_valid.npy", mmap_mode="r"
        )
        self.rays = []
        for i in self.indices:
            row = self.rows[i]
            rgb = Path(row["rgb_path"])
            k = (
                np.asarray(read_json(rgb.with_suffix(".json"))["intrinsics"])
                .reshape(3, 3)
                .copy()
            )
            with Image.open(rgb) as image:
                k[:2] *= image.width / 1920
            self.rays.append(ray_axes(row["box"], k))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        x = put_rays(
            torch.from_numpy(np.array(self.x[i], dtype="float32")), self.rays[index]
        )
        z = torch.from_numpy(np.array(self.z[i], dtype="float32"))
        valid = torch.from_numpy(np.array(self.v[i], dtype="float32"))
        target = centre(z, valid) * (4.5 / self.lengths[self.rows[i]["car"]]["length"])
        return x, target, valid, index


class RayNet(GlobalShapeNet):
    use_rays = True

    def shape_forward(self, x):
        if not self.use_rays:
            x = x.clone()
            x[:, 5:] = 0
        return super().forward(x, x[:, 4]) + centre(x[:, 3] * 80, x[:, 4])


class SplitInput(nn.Module):
    """Separate learning rates; the two convolutions fuse exactly for export."""

    def __init__(self, original):
        super().__init__()
        self.base = nn.Conv2d(5, 24, 3, padding=1)
        self.rays = nn.Conv2d(2, 24, 3, padding=1, bias=False)
        with torch.no_grad():
            self.base.weight.copy_(original.weight[:, :5])
            self.base.bias.copy_(original.bias)
            self.rays.weight.zero_()

    def forward(self, x):
        return self.base(x[:, :5]) + self.rays(x[:, 5:])


def export_state(model):
    state = dict(model.state_dict())
    state["e0.0.weight"] = torch.cat(
        (state.pop("e0.0.base.weight"), state.pop("e0.0.rays.weight")), 1
    )
    state["e0.0.bias"] = state.pop("e0.0.base.bias")
    return state


def train(
    seed=42,
    source="real",
    strength=0.1,
    epochs=12,
    base_rate=1e-5,
    ray_rate=1e-4,
    shared=False,
    distill=False,
    rays=True,
    initialize="student",
    angle_strength=0,
    teacher_mode="D",
    initial_checkpoint=None,
    teacher_root=None,
):
    tag = f"rays_{source}_l{strength:g}_base{base_rate:g}_seed{seed}" + (
        "_shared" if shared else ""
    )
    if distill:
        tag += "_kd" + teacher_mode
    if not rays:
        tag += "_norays"
    if initialize != "student":
        tag += f"_init{initialize}"
    if angle_strength:
        tag += f"_view{angle_strength:g}"
    folder = RUN / tag
    folder.mkdir(parents=True, exist_ok=True)
    for filename in (
        "ray_shape_v8.py",
        "train_shape_refiner_v2.py",
        "angle_distill_v5.py",
        "train_feature_distill_v5.py",
    ):
        shutil.copy2(Path("scripts") / filename, folder / filename)
    seed_all(seed)
    road, val = RoadData(), RoadData("val")
    auxiliary = RealData() if source == "real" else RoadData(relative=True)
    loader = DataLoader(
        road,
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 3000),
    )
    auxiliary_loader = DataLoader(
        auxiliary,
        batch_size=8,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed + 4000),
    )
    model = RayNet()
    model.use_rays = rays
    initial = Path(
        f"runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed{seed}_initB_flip/best.pt"
    )
    if initialize == "B":
        initial = Path(f"runs/angle_distill_v5/teacher_B_seed{seed}/best.pt")
    if initial_checkpoint is not None:
        initial = Path(initial_checkpoint)
    model.load_state_dict(
        torch.load(initial, map_location="cpu", weights_only=False)["model"]
    )
    model.e0[0] = SplitInput(model.e0[0])
    model.cuda()
    head = nn.Conv2d(24, 1, 1).cuda()
    head.load_state_dict(model.output.state_dict())
    features = {}
    model.d0.register_forward_hook(
        lambda module, args, result: features.update(decoder=result)
    )
    if distill:
        teacher, _ = load_teacher(teacher_mode, seed, root=teacher_root)
        teacher.requires_grad_(False)
        teacher_features, student_features = capture(teacher), capture(model)
        alphas = torch.tensor([float(r["alpha_rad"]) for r in road.rows], device="cuda")
    if angle_strength:
        angle_head = nn.Linear(128, 2).cuda()
        if not distill:
            student_features = capture(model)
            alphas = torch.tensor(
                [float(r["alpha_rad"]) for r in road.rows], device="cuda"
            )
        if source == "real":
            labels = {
                (r["car"], r["frame"]): r["alpha_rad"]
                for r in read_json(RUN / "geometric_angles.json")["rows"]
            }
            extra_angles = [
                labels[(auxiliary.rows[i]["car"], auxiliary.rows[i]["frame"])]
                for i in auxiliary.indices
            ]
        else:
            extra_angles = [float(r["alpha_rad"]) for r in auxiliary.rows]
        extra_angles = torch.tensor(extra_angles, device="cuda")
    ray_parameters = list(model.e0[0].rays.parameters())
    base_parameters = [
        p for p in model.parameters() if all(p is not q for q in ray_parameters)
    ]
    optimizer = torch.optim.AdamW(
        [
            dict(params=base_parameters, lr=base_rate),
            dict(params=ray_parameters, lr=ray_rate),
            dict(params=head.parameters(), lr=ray_rate),
        ]
    )
    if angle_strength:
        optimizer.add_param_group(dict(params=angle_head.parameters(), lr=ray_rate))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0)
    baseline = student_evaluate(model, val)
    best = baseline["shape_mae_m"]

    def save(epoch, metrics, filename="best.pt"):
        torch.save(
            dict(
                model=export_state(model),
                relative_head=head.state_dict(),
                kind="camera_ray_shape_student" if rays else "relative_shape_student",
                seed=seed,
                source=source,
                epoch=epoch,
                validation=metrics,
                initial=str(initial),
                strength=strength,
                base_rate=base_rate,
                ray_rate=ray_rate,
                shared=shared,
                distill=distill,
                rays=rays,
                initialize=initialize,
                angle_strength=angle_strength,
                distillation_teacher=teacher_mode if distill else None,
                angle_head=angle_head.state_dict() if angle_strength else None,
                normalization="4.5*center(Z)/reconstructed_length",
                input="RGB,D0/80,instance mask"
                + (",known ray x,known ray y" if rays else ""),
            ),
            folder / filename,
        )

    # Verify activation of camera inputs preserves the original starting prediction.
    save(0, baseline)
    (folder / "protocol.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                source=source,
                strength=strength,
                epochs=epochs,
                initial=str(initial),
                primary_observations=len(road),
                auxiliary_observations=len(auxiliary),
                validation_observations=len(val),
                base_rate=base_rate,
                ray_rate=ray_rate,
                shared=shared,
                distill=distill,
                rays=rays,
                initialize=initialize,
                angle_strength=angle_strength,
                distillation_teacher=teacher_mode if distill else None,
                checkpoint_selection="lowest Scene18 validation shape MAE, including epoch 0",
                sealed="Scene20 test and 15-deg-right until selection",
                baseline=baseline,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        extra = iter(auxiliary_loader)
        losses, extra_losses = [], []
        for x, truth, valid, indices in loader:
            try:
                ex, ez, ev, extra_indices = next(extra)
            except StopIteration:
                extra = iter(auxiliary_loader)
                ex, ez, ev, extra_indices = next(extra)
            x, truth, valid = x.cuda(), truth.cuda(), valid.cuda()
            ex, ez, ev = ex.cuda(), ez.cuda(), ev.cuda()
            n = len(x)
            inputs = torch.cat((x, ex))
            if distill:
                tx = x.clone()
                angle = alphas[indices.cuda()]
                tx[:, 5:] = 0
                if teacher_mode == "D":
                    tx[:, 5] = angle.cos()[:, None, None]
                    tx[:, 6] = angle.sin()[:, None, None]
            flipped = torch.rand(len(inputs), device="cuda") < 0.5
            inputs[flipped] = inputs[flipped].flip(-1)
            inputs[flipped, 5] *= -1
            truth[flipped[:n]] = truth[flipped[:n]].flip(-1)
            valid[flipped[:n]] = valid[flipped[:n]].flip(-1)
            ez[flipped[n:]] = ez[flipped[n:]].flip(-1)
            ev[flipped[n:]] = ev[flipped[n:]].flip(-1)
            if distill:
                with torch.no_grad():
                    reference = teacher(tx, tx[:, 4]) + centre(tx[:, 3] * 80, tx[:, 4])
                    reference[flipped[:n]] = reference[flipped[:n]].flip(-1)
                    aligned = {
                        key: value.clone() for key, value in teacher_features.items()
                    }
                    for value in aligned.values():
                        value[flipped[:n]] = value[flipped[:n]].flip(-1)
            prediction = model.shape_forward(inputs)
            primary = geometry_loss(prediction[:n], truth, valid)
            if distill:
                kd = geometry_loss(prediction[:n], reference, valid) + pair_loss(
                    prediction[:n], reference, valid
                )
                hint = affinity_loss(
                    {key: value[:n] for key, value in student_features.items()},
                    aligned,
                    inputs[:n, 4],
                )
                primary = primary + 0.1 * kd + 0.5 * hint
            if source != "none":
                relative = (
                    prediction[n:] if shared else head(features["decoder"][n:])[:, 0]
                )
                additional = geometry_loss(relative, ez, ev)
            else:
                additional = primary.new_zeros(())
            loss = primary + strength * additional
            if angle_strength:
                middle = student_features["middle"]
                weight = F.interpolate(
                    inputs[:, 4:5], size=middle.shape[-2:], mode="area"
                )
                pooled = (middle * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(
                    1e-6
                )
                vector = F.normalize(angle_head(pooled), dim=1)
                theta = torch.cat(
                    (alphas[indices.cuda()], extra_angles[extra_indices.cuda()])
                )
                angle_target = torch.stack((theta.cos(), theta.sin()), 1)
                angle_target[flipped, 0] *= -1
                angle_error = 1 - (vector * angle_target).sum(1)
                loss = loss + angle_strength * angle_error[:n].mean()
                if source != "none":
                    loss = loss + angle_strength * angle_error[n:].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            extra_losses.append(additional.item())
        metrics = student_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                auxiliary_loss=float(np.mean(extra_losses)),
                **metrics,
            ),
        )
        if metrics["shape_mae_m"] < best:
            best = metrics["shape_mae_m"]
            save(epoch, metrics)
        scheduler.step()
    save(epochs, metrics, "last.pt")
    return dict(
        tag=tag,
        seed=seed,
        source=source,
        initial_shape_mae_m=baseline["shape_mae_m"],
        best_shape_mae_m=best,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sources", nargs="+", default=["none", "real", "vkitti"])
    p.add_argument("--strength", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--base-rate", type=float, default=1e-5)
    p.add_argument("--shared", action="store_true")
    p.add_argument("--distill", action="store_true")
    p.add_argument("--without-rays", action="store_true")
    p.add_argument("--initialize", choices=["student", "B"], default="student")
    p.add_argument("--angle-strength", type=float, default=0)
    args = p.parse_args()
    torch.set_num_threads(4)
    results = []
    for source in args.sources:
        results.append(
            train(
                args.seed,
                source,
                args.strength,
                args.epochs,
                args.base_rate,
                shared=args.shared,
                distill=args.distill,
                rays=not args.without_rays,
                initialize=args.initialize,
                angle_strength=args.angle_strength,
            )
        )
        summary_tag = (
            f"pilot_seed{args.seed}_{'shared' if args.shared else 'aux'}"
            + ("_kdD" if args.distill else "")
            + ("_norays" if args.without_rays else "")
        )
        summary_tag += (
            f"_init{args.initialize}_view{args.angle_strength:g}_base{args.base_rate:g}"
        )
        (RUN / f"{summary_tag}.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
