"""Relative-shape pretraining -> road angle teachers -> angle-free student."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from angle_distill_v5 import seed_all, log, legacy_evaluate, write_json
from train_shape_refiner import VehicleShapeDataset
from train_shape_refiner_v2 import GlobalShapeNet, gradient_error
from train_feature_distill_v5 import train as distill
from realcar_transfer_v7 import RUN, pretrain


def teacher(mode, seed, initial, root, zero_angle=False):
    folder = root / f"teacher_{mode}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    data = DataLoader(VehicleShapeDataset("train", mode), batch_size=16, shuffle=True)
    val = DataLoader(VehicleShapeDataset("val", mode), batch_size=16)
    model = GlobalShapeNet().cuda()
    model.load_state_dict(
        torch.load(initial, weights_only=False, map_location="cpu")["model"]
    )
    if zero_angle:
        with torch.no_grad():
            model.e0[0].weight[:, 5:].zero_()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for epoch in range(1, 16):
        model.train()
        losses = []
        for x, target, valid, _ in data:
            x, target, valid = x.cuda(), target.cuda(), valid.float().cuda()
            error = model(x, valid) - target
            loss = (error.abs() * valid).sum() / valid.sum()
            loss += 2 * gradient_error(error, valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        score = legacy_evaluate(model, val)
        log(
            folder,
            dict(
                epoch=epoch, loss=float(np.mean(losses)), validation_shape_mae_m=score
            ),
        )
        if score < best:
            best = score
            torch.save(
                dict(
                    model=model.state_dict(),
                    mode=mode,
                    seed=seed,
                    epoch=epoch,
                    initial=str(initial),
                    zero_angle_opening=zero_angle,
                    validation_shape_mae_m=score,
                ),
                folder / "best.pt",
            )


def run(seed, source, zero_angle=False):
    original_root = RUN / f"cascade_car_{source}"
    root = Path(str(original_root) + "_zeroangle") if zero_angle else original_root
    root.mkdir(exist_ok=True)
    initial_folder = RUN / f"pretrain_expanded_car_seed{seed}"
    if source == "vkitti":
        initial_folder = Path(str(initial_folder) + "_vkitticontrol")
    initial = initial_folder / "last.pt"
    # Reuse the completed seed-42 real run only when its saved best IS epoch 20.
    if source == "real" and seed == 42 and not initial.exists():
        saved = torch.load(
            initial_folder / "best.pt", weights_only=False, map_location="cpu"
        )
        assert saved["epoch"] == 20
        shutil.copyfile(initial_folder / "best.pt", initial)
    if not initial.exists():
        pretrain(seed, "expanded", "car", epochs=20, control=source == "vkitti")
    metadata = dict(
        seed=seed,
        source=source,
        pretrain_steps=560,
        road_teacher_epochs=15,
        student_epochs=15,
        initial=str(initial),
        initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
        recipe="Existing v5 transported-affinity student; full FP32 road training; no real absolute angles",
        zero_angle_opening=zero_angle,
    )
    write_json(root / f"protocol_seed{seed}.json", metadata)
    for mode in ("B", "D"):
        previous = original_root / f"teacher_B_seed{seed}/best.pt"
        if mode == "B" and zero_angle and previous.exists():
            # B's angle inputs are zero, so these unused weights do not change
            # its visual function. Reuse the completed B teacher.
            target = root / f"teacher_B_seed{seed}"
            target.mkdir(exist_ok=True)
            state = torch.load(previous, map_location="cpu", weights_only=False)
            state["model"]["e0.0.weight"][:, 5:].zero_()
            state["copied_from"] = str(previous)
            state["zero_angle_opening"] = True
            torch.save(state, target / "best.pt")
            shutil.copyfile(previous.parent / "history.jsonl", target / "history.jsonl")
        else:
            teacher(mode, seed, initial, root, zero_angle)
    result = distill(
        "D",
        seed,
        feature_strength=0.5,
        strength=0.1,
        initialize="B",
        warped=True,
        output_root=root,
        teacher_root=root,
    )
    write_json(root / f"student_result_seed{seed}.json", result)
    return {"source": source, "root": str(root), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--sources", nargs="+", choices=["real", "vkitti"], default=["real", "vkitti"]
    )
    parser.add_argument("--zero-angle", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    snapshot = RUN / (
        "cascade_zeroangle_source" if args.zero_angle else "cascade_source"
    )
    snapshot.mkdir(exist_ok=True)
    for name in (
        "cascade_realcar_v7.py",
        "realcar_transfer_v7.py",
        "angle_distill_v5.py",
        "train_feature_distill_v5.py",
    ):
        shutil.copyfile(Path("scripts") / name, snapshot / name)
    results = []
    for seed in args.seeds:
        for source in args.sources:
            results.append(run(seed, source, args.zero_angle))
            name = (
                "cascade_zeroangle_pilot.json"
                if args.zero_angle
                else "cascade_pilot.json"
            )
            write_json(RUN / name, results)
