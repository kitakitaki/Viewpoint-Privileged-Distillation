"""Four-stage prototype: frozen priors, circular angles, shape transfer, and gating.

Run cache_v3_priors.py for both datasets first. Scene06 calibrates the gate;
Scene18 selects checkpoints; Scene20 is exploratory evaluation, not a fresh test.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from train_shape_refiner_v2 import ConvBlock

RUN = Path("runs/two_dataset_v3")
BINS = 36
CENTRES = torch.arange(BINS) * 2 * math.pi / BINS - math.pi


def log(name, record):
    with (RUN / f"{name}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(name, json.dumps(record), flush=True)


def centre(x, m):
    return (
        x
        - (x * m).sum((-2, -1), keepdim=True)
        / m.sum((-2, -1), keepdim=True).clamp_min(1)
    ) * m


def per_mean(x, m):
    return (x * m).sum((-2, -1)) / m.sum((-2, -1)).clamp_min(1)


def common(raw):
    rgb, d, m = raw[:, :3], raw[:, 3], raw[:, 4]
    mean = per_mean(d, m).clamp_min(0.1)
    shape = centre(d, m)
    std = per_mean(shape.square(), m).sqrt().clamp_min(0.05)
    features = torch.cat(
        (
            rgb,
            (shape / std[:, None, None])[:, None],
            m[:, None],
            torch.log(mean)[:, None, None, None].expand(-1, 1, *m.shape[-2:]) / 5,
            torch.log(std)[:, None, None, None].expand(-1, 1, *m.shape[-2:]) / 5,
        ),
        1,
    )
    return features, mean, shape, m


class Samples(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.items = []
        for row in rows:
            with np.load(row["file"]) as z:
                i = row["index"]
                self.items.append(
                    (
                        torch.from_numpy(z[f"x{i}"].copy()),
                        torch.from_numpy(z[f"z{i}"].copy()),
                        torch.from_numpy(z[f"v{i}"].astype("float32")),
                    )
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return (
            *self.items[i],
            torch.tensor(self.rows[i]["alpha"], dtype=torch.float32),
            i,
        )


class AngleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18(weights=None)
        self.net.fc = nn.Linear(512, 2)
        state = torch.load(
            "runs/viewpoint_v1/best.pt", map_location="cpu", weights_only=False
        )["model"]
        self.net.load_state_dict(
            {k.removeprefix("encoder."): v for k, v in state.items()}
        )
        old = self.net.conv1
        self.net.conv1 = nn.Conv2d(5, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            self.net.conv1.weight.zero_()
            self.net.conv1.weight[:, :3] = old.weight
        self.net.fc = nn.Linear(512, BINS)
        for name, p in self.net.named_parameters():
            p.requires_grad = name.startswith(("conv1", "layer4", "fc"))

    def forward(self, x):
        rgb = (x[:, :3] - 0.45) / 0.225
        d = x[:, 3:4]
        m = x[:, 4:5]
        a = per_mean(d[:, 0], m[:, 0]).clamp_min(0.1)
        return self.net(torch.cat((rgb, d / a[:, None, None, None], m), 1))

    def distribution(self, x):
        p = self(x).softmax(1)
        bins = CENTRES.to(x.device)
        basis = torch.stack((bins.cos(), bins.sin()), 1)
        mean = p @ basis
        vector = F.normalize(mean, dim=1)
        second = torch.einsum("bk,ki,kj->bij", p, basis, basis)
        cov = second - mean[:, :, None] * mean[:, None, :]
        entropy = -(p * (p + 1e-8).log()).sum(1) / math.log(BINS)
        uncertainty = torch.stack(
            (entropy, mean.norm(dim=1), cov[:, 0, 0], cov[:, 1, 1], cov[:, 0, 1]), 1
        )
        return vector, uncertainty


class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0 = ConvBlock(9, 16)
        self.e1 = ConvBlock(16, 32)
        self.e2 = ConvBlock(32, 64)
        self.mid = ConvBlock(64, 96)
        self.d2 = ConvBlock(160, 64)
        self.d1 = ConvBlock(96, 32)
        self.d0 = ConvBlock(48, 16)
        self.shape = nn.Conv2d(16, 1, 1)
        self.offset = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1))
        self.log_gain = nn.Parameter(torch.tensor(math.log(0.03)))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, raw, u, metric=True):
        x, mean, oldshape, m = common(raw)
        x = torch.cat((x, u[:, :, None, None].expand(-1, -1, *m.shape[-2:])), 1)
        e0 = self.e0(x)
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        mid = self.mid(F.avg_pool2d(e2, 2))

        def up(a, b):
            return torch.cat(
                (
                    F.interpolate(
                        a, size=b.shape[-2:], mode="bilinear", align_corners=False
                    ),
                    b,
                ),
                1,
            )

        y = self.d0(up(self.d1(up(self.d2(up(mid, e2)), e1)), e0))
        shape = centre(self.shape(y)[:, 0], m)
        if not metric:
            return shape
        b = self.offset(mid.mean((2, 3)))[:, 0]
        # A single angle-conditioned branch produces both shape and mean correction.
        correction = (
            mean[:, None, None] * (self.log_gain.exp() * shape + b[:, None, None])
            - oldshape
        )
        return correction * m


class Gate(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(11, 24), nn.ReLU(), nn.Linear(24, 1), nn.Sigmoid())


def gate_features(raw, uncertainty, correction, score):
    _, a, shape, m = common(raw)
    features = torch.stack(
        (
            a.log() / 5,
            per_mean(shape.square(), m).sqrt() / a,
            m.mean((1, 2)),
            per_mean(correction.abs(), m) / a,
            per_mean(correction, m) / a,
            score,
        ),
        1,
    )
    return torch.cat((uncertainty, features), 1)


def gradient_loss(diff, valid):
    losses = []
    for step in (1, 4):
        mh = valid[:, :, step:] * valid[:, :, :-step]
        mv = valid[:, step:, :] * valid[:, :-step, :]
        loss = ((diff[:, :, step:] - diff[:, :, :-step]).abs() * mh).sum() + (
            (diff[:, step:, :] - diff[:, :-step, :]).abs() * mv
        ).sum()
        losses.append(loss / (mh.sum() + mv.sum()).clamp_min(1))
    return sum(losses) / len(losses)


def loss_depth(pred, z, v):
    diff = pred - z
    return (
        per_mean(diff.abs(), v).mean()
        + 0.5 * per_mean(centre(pred, v).sub(centre(z, v)).abs(), v).mean()
        + gradient_loss(diff, v)
    )


@torch.no_grad()
def eval_angle(model, data):
    model.eval()
    errors = []
    for x, z, v, a, i in DataLoader(data, batch_size=32):
        u, _ = model.distribution(x.cuda())
        estimate = torch.atan2(u[:, 1], u[:, 0]).cpu()
        errors.extend(
            torch.atan2(torch.sin(estimate - a), torch.cos(estimate - a))
            .abs()
            .mul(180 / math.pi)
            .tolist()
        )
    return float(np.mean(errors))


def angle_train(real, vk):
    rows = [
        r
        for r in vk
        if r["split"] == "train" and r["scene"] != "Scene06" and r["iou"] >= 0.5
    ]
    pseudo = [r for r in real if r["split"] == "train"]
    val = Samples([r for r in vk if r["split"] == "val" and r["iou"] >= 0.5])
    data = Samples(rows + pseudo)
    model = AngleNet().cuda()
    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4
    )
    best = float("inf")
    for epoch in range(1, 9):
        model.train()
        for module in (
            model.net.bn1,
            model.net.layer1,
            model.net.layer2,
            model.net.layer3,
        ):
            module.eval()
        losses = []
        for x, z, v, a, i in DataLoader(data, batch_size=24, shuffle=True):
            x, a = x.cuda(), a.cuda()
            bins = CENTRES.cuda()
            target = (8 * torch.cos(a[:, None] - bins)).softmax(1)
            logits = model(x)
            weight = torch.tensor(
                [1.0 if data.rows[j]["dataset"] == "vkitti" else 0.2 for j in i],
                device="cuda",
            )
            loss = (
                -(target * logits.log_softmax(1)).sum(1) * weight
            ).sum() / weight.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        mae = eval_angle(model, val)
        log("angle_history", dict(epoch=epoch, loss=np.mean(losses), val_mae_deg=mae))
        if mae < best:
            best = mae
            torch.save(
                dict(model=model.state_dict(), epoch=epoch, val_mae_deg=mae),
                RUN / "angle.pt",
            )
    return load_angle()


def load_angle():
    model = AngleNet().cuda()
    model.load_state_dict(torch.load(RUN / "angle.pt", weights_only=False)["model"])
    return model.eval()


@torch.no_grad()
def vectors(angle, x, a, mode):
    if mode == "B":
        return torch.zeros(len(x), 2, device="cuda")
    if mode == "D":
        return torch.stack((a.cos(), a.sin()), 1).cuda()
    return angle.distribution(x)[0]


@torch.no_grad()
def evaluate_shape(model, data, angle, mode, metric):
    model.eval()
    errors = []
    for x, z, v, a, i in DataLoader(data, batch_size=24):
        x, z, v, a = x.cuda(), z.cuda(), v.cuda(), a.cuda()
        pred = model(x, vectors(angle, x, a, mode), metric)
        if metric:
            err = per_mean(centre(x[:, 3] + pred, v).sub(centre(z, v)).abs(), v)
        else:
            target = centre(z, v)
            std = per_mean(target.square(), v).sqrt().clamp_min(0.02)
            err = per_mean((pred - target / std[:, None, None]).abs(), v)
        errors.extend(err.tolist())
    return float(np.mean(errors))


def shape_train(real, vk, angle, mode, pretrain=True):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = ShapeNet().cuda()
    for metric, epochs in [(False, 8), (True, 12)]:
        if not metric and not pretrain:
            continue
        source = vk if metric else real
        train = Samples(
            [
                r
                for r in source
                if r["split"] == "train" and (not metric or r["scene"] != "Scene06")
            ]
        )
        val = Samples([r for r in source if r["split"] == "val"])
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        best = float("inf")
        tag = (
            f"{mode}"
            + ("" if pretrain else "_scratch")
            + "_"
            + ("metric" if metric else "pretrain")
        )
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for x, z, v, a, i in DataLoader(train, batch_size=16, shuffle=True):
                x, z, v, a = x.cuda(), z.cuda(), v.cuda(), a.cuda()
                # 3DRealCar angles are explicitly pseudo labels, not GT.
                u = vectors(angle, x, a, "D" if not metric and mode != "B" else mode)
                if metric and mode == "C":
                    noise = torch.randn(len(x), device="cuda") * 0.2
                    c, s = noise.cos(), noise.sin()
                    u = torch.stack(
                        (u[:, 0] * c - u[:, 1] * s, u[:, 0] * s + u[:, 1] * c), 1
                    )
                pred = model(x, u, metric)
                if metric:
                    loss = loss_depth(x[:, 3] + pred, z, v)
                else:
                    target = centre(z, v)
                    std = per_mean(target.square(), v).sqrt().clamp_min(0.02)
                    target = target / std[:, None, None]
                    diff = pred - target
                    loss = per_mean(diff.abs(), v).mean() + gradient_loss(diff, v)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            score = evaluate_shape(
                model, val, angle, mode if metric or mode == "B" else "D", metric
            )
            log(
                tag,
                dict(
                    epoch=epoch,
                    loss=np.mean(losses),
                    val_shape_mae=score,
                    unit="metres" if metric else "standardized",
                ),
            )
            if score < best:
                best = score
                torch.save(
                    dict(model=model.state_dict(), epoch=epoch, val=score),
                    RUN / f"{tag}.pt",
                )
        model.load_state_dict(
            torch.load(RUN / f"{tag}.pt", weights_only=False)["model"]
        )


@torch.no_grad()
def collect(model, angle, data, mode):
    model.eval()
    records = []
    for x, z, v, a, indices in DataLoader(data, batch_size=24):
        x, z, v = x.cuda(), z.cuda(), v.cuda()
        u, unc = angle.distribution(x)
        if mode == "B":
            u = torch.zeros_like(u)
        if mode == "D":
            u = torch.stack((a.cos(), a.sin()), 1).cuda()
        delta = model(x, u)
        score = torch.tensor([data.rows[i]["score"] for i in indices], device="cuda")
        feat = gate_features(x, unc, delta, score)
        for j, i in enumerate(indices):
            records.append(
                dict(
                    row=data.rows[i],
                    x=x[j].cpu(),
                    z=z[j].cpu(),
                    v=v[j].cpu(),
                    delta=delta[j].cpu(),
                    features=feat[j].cpu(),
                )
            )
    return records


def gate_train(records):
    model = Gate()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    x = torch.stack([r["features"] for r in records])
    targets = []
    weights = []
    for r in records:
        delta, z, d0, v = r["delta"], r["z"], r["x"][3], r["v"]
        residual = z - d0
        denominator = (delta.square() * v).sum() + 0.5 * (
            centre(delta, v).square() * v
        ).sum()
        numerator = (delta * residual * v).sum() + 0.5 * (
            centre(delta, v) * centre(residual, v) * v
        ).sum()
        targets.append((numerator / denominator.clamp_min(1e-6)).clamp(0, 1))
        weights.append((denominator / v.sum()).sqrt())
    y = torch.stack(targets)
    w = torch.stack(weights)
    w = w / w.mean()
    for epoch in range(200):
        pred = model(x)[:, 0]
        loss = ((pred - y).square() * w).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(
        dict(
            model=model.state_dict(),
            samples=len(records),
            objective="clipped least-squares gate with absolute and centered residuals",
            training_scene="Scene06",
        ),
        RUN / "gate.pt",
    )
    log(
        "gate_fit",
        dict(
            samples=len(records),
            target_mean=y.mean().item(),
            pred_mean=model(x).mean().item(),
            weighted_mse=loss.item(),
        ),
    )
    return model.eval()


def summarize(records, gate=None):
    methods = {k: [] for k in ["baseline", "ungated", "gated", "oracle_gate"]}
    for r in records:
        d0, z, v, delta = r["x"][3], r["z"], r["v"], r["delta"]
        g = gate(r["features"][None])[0, 0].item() if gate else 1.0
        oracle = (
            (((z - d0) * delta * v).sum() / (delta.square() * v).sum().clamp_min(1e-6))
            .clamp(0, 1)
            .item()
        )
        for name, w in [
            ("baseline", 0.0),
            ("ungated", 1.0),
            ("gated", g),
            ("oracle_gate", oracle),
        ]:
            p = d0 + w * delta
            methods[name].append(
                dict(
                    shape_mae_m=per_mean((centre(p, v) - centre(z, v)).abs(), v).item(),
                    absolute_mae_m=per_mean((p - z).abs(), v).item(),
                    mean_depth_error_m=(per_mean(p, v) - per_mean(z, v)).abs().item(),
                    weight=w,
                )
            )
    return {
        name: {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        for name, rows in methods.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["angle", "shape", "gate", "all", "ablation"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    real = json.loads((RUN / "realcar_rois.json").read_text())
    vk = json.loads((RUN / "vkitti_rois.json").read_text())
    for r in vk:
        if r["iou"] < 0.5:
            r["alpha"] = r["pseudo_alpha"]
    if args.stage in ("angle", "all"):
        angle_train(real, vk)
    angle = load_angle()
    if args.stage == "ablation":
        shape_train(real, vk, angle, "C", pretrain=False)
        model = ShapeNet().cuda()
        model.load_state_dict(
            torch.load(RUN / "C_scratch_metric.pt", weights_only=False)["model"]
        )
        result = {}
        for split in ["val", "test"]:
            records = collect(
                model, angle, Samples([r for r in vk if r["split"] == split]), "C"
            )
            torch.save(records, RUN / f"C_scratch_predictions_{split}.pt")
            result[split] = summarize(records)
        (RUN / "scratch_results.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
    if args.stage in ("shape", "all"):
        for mode in ["B", "D", "C"]:
            shape_train(real, vk, angle, mode)
    if args.stage in ("gate", "all"):
        result = {
            "protocol": {
                "realcar_angles": "viewpoint_v1 pseudo labels, not verified ground truth",
                "new_head_train": "Scene01/02",
                "gate_calibration": "Scene06",
                "validation": "Scene18",
                "exploratory_test": "Scene20",
                "mask": "COCO Mask R-CNN predictions",
                "seed": 42,
            },
            "angle": {},
        }
        for split in ["val", "test"]:
            data = Samples([r for r in vk if r["split"] == split and r["iou"] >= 0.5])
            result["angle"][split] = eval_angle(angle, data)
        for mode in ["B", "D", "C"]:
            model = ShapeNet().cuda()
            model.load_state_dict(
                torch.load(RUN / f"{mode}_metric.pt", weights_only=False)["model"]
            )
            model.eval()
            calibration = collect(
                model, angle, Samples([r for r in vk if r["scene"] == "Scene06"]), mode
            )
            gate = gate_train(calibration) if mode == "C" else None
            result[mode] = {}
            pre = ShapeNet().cuda()
            pre.load_state_dict(
                torch.load(RUN / f"{mode}_pretrain.pt", weights_only=False)["model"]
            )
            result[mode]["realcar_pretrain"] = {
                s: evaluate_shape(
                    pre,
                    Samples([r for r in real if r["split"] == s]),
                    angle,
                    "B" if mode == "B" else "D",
                    False,
                )
                for s in ["val", "test"]
            }
            for split in ["val", "test"]:
                records = collect(
                    model, angle, Samples([r for r in vk if r["split"] == split]), mode
                )
                result[mode][split] = summarize(records, gate)
                torch.save(records, RUN / f"{mode}_predictions_{split}.pt")
            (RUN / "results.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
