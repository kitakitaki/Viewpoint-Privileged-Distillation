"""Cache passenger-car crops, scanner depth and high-confidence pixels."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from cache_v3_priors import crop, square
from train_depth_baseline import DepthNet

RUN = Path("runs/realcar_transfer_v7")
ROOT = Path("data/realcar_v7")


@torch.no_grad()
def main():
    global RUN, ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--selection-run", type=Path, default=RUN)
    parser.add_argument("--reuse-root", type=Path)
    args = parser.parse_args()
    ROOT, RUN = args.root, args.run
    ROOT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    selection = json.loads(
        (args.selection_run / "selection.json").read_text(encoding="utf-8")
    )
    if args.available:
        # Keep the frozen vehicle split and include every complete local capture.
        splits = {r["car"]: r["split"] for r in selection["frames_manifest"]}
        available = []
        for car, split in sorted(splits.items()):
            folder = Path("data/3drealcar_sample/HQ200") / car
            for rgb in sorted(folder.glob("frame_*.jpg")):
                stem = rgb.stem[6:]
                if all(
                    (folder / name).exists()
                    for name in (
                        f"frame_{stem}.json",
                        f"depth_{stem}.png",
                        f"conf_{stem}.png",
                    )
                ):
                    available.append(
                        dict(car=car, split=split, frame=stem, rgb_path=str(rgb))
                    )
        selection["frames_manifest"] = available
    else:
        assert selection["download_complete"]
    (RUN / "cached_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    fragments = ROOT / "frames"
    fragments.mkdir(parents=True, exist_ok=True)
    detector = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    depth = DepthNet().cuda().eval()
    depth.load_state_dict(
        torch.load(
            "runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False
        )["model"]
    )
    rows = []
    rejected = []
    for number, row in enumerate(selection["frames_manifest"]):
        rgb_path = Path(row["rgb_path"])
        key = row["car"].replace(" ", "_") + "_" + row["frame"]
        target = fragments / (key + ".npz")
        metadata = fragments / (key + ".json")
        if args.reuse_root and not metadata.exists():
            old_metadata = args.reuse_root / "frames" / metadata.name
            if old_metadata.exists():
                record = json.loads(old_metadata.read_text(encoding="utf-8"))
                if record["accepted"]:
                    shutil.copy2(record["file"], target)
                    record["file"] = str(target)
                metadata.write_text(json.dumps(record, indent=2), encoding="utf-8")
        if metadata.exists():
            record = json.loads(metadata.read_text(encoding="utf-8"))
            (rows if record["accepted"] else rejected).append(record)
            continue
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        image = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).cuda()
        # Scanner supervision is low-resolution; a 960-pixel detector image is sufficient.
        factor = min(1.0, 960 / max(rgb.shape[:2]))
        small = F.interpolate(
            image[None], scale_factor=factor, mode="bilinear", align_corners=False
        )[0]
        detection = detector([small])[0]
        candidates = []
        for i, (label, score) in enumerate(
            zip(detection["labels"].tolist(), detection["scores"].tolist())
        ):
            if label not in (3, 6, 8) or score < 0.7:
                continue
            mask = (
                F.interpolate(
                    detection["masks"][i : i + 1],
                    size=rgb.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                .cpu()
                .numpy()
                > 0.5
            )
            area = mask.sum()
            if area < 3000:
                continue
            centre = np.argwhere(mask).mean(0) / rgb.shape[:2]
            candidates.append((area / (1 + 4 * ((centre - 0.5) ** 2).sum()), i, mask))
        record = dict(row, accepted=False)
        if candidates:
            _, i, mask = max(candidates, key=lambda r: r[0])
            box = square((detection["boxes"][i] / factor).cpu().tolist())
            folder = rgb_path.parent
            stem = row["frame"]
            z = (
                np.array(Image.open(folder / f"depth_{stem}.png"), dtype="float32")
                / 1000
            )
            confidence = np.array(Image.open(folder / f"conf_{stem}.png")) == 2
            z = np.asarray(
                Image.fromarray(z).resize(
                    (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                )
            )
            confidence = (
                np.asarray(
                    Image.fromarray(confidence.astype("uint8")).resize(
                        (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
                    )
                )
                > 0
            )
            prior = depth(
                F.interpolate(
                    image[None], size=(192, 640), mode="bilinear", align_corners=False
                )
            )
            prior = (
                F.interpolate(
                    prior, size=rgb.shape[:2], mode="bilinear", align_corners=False
                )[0, 0]
                .cpu()
                .numpy()
            )
            mc = crop(mask.astype("uint8"), box, True).astype(bool)
            vc = mc & crop(confidence.astype("uint8"), box, True).astype(bool)
            zc = crop(z, box, True)
            vc &= (zc > 0) & np.isfinite(zc)
            if vc.sum() >= 256 and vc.sum() / max(mc.sum(), 1) >= 0.15:
                x = np.concatenate(
                    (
                        crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                        crop(prior, box)[None] / 80,
                        mc[None].astype("float32"),
                        np.zeros((2, 128, 128), dtype="float32"),
                    ),
                    axis=0,
                )
                np.savez_compressed(target, x=x, z=zc, valid=vc)
                camera = json.loads((folder / f"frame_{stem}.json").read_text())
                position = np.asarray(camera["cameraPoseARFrame"]).reshape(4, 4)[:3, 3]
                record.update(
                    accepted=True,
                    file=str(target),
                    box=box,
                    score=float(detection["scores"][i]),
                    valid_pixels=int(vc.sum()),
                    mask_pixels=int(mc.sum()),
                    depth_mean=float(zc[vc].mean()),
                    depth_std=float(zc[vc].std()),
                    camera_position=position.tolist(),
                )
        metadata.write_text(json.dumps(record, indent=2), encoding="utf-8")
        (rows if record["accepted"] else rejected).append(record)
        if (number + 1) % 50 == 0:
            print(
                "cache",
                number + 1,
                "/",
                len(selection["frames_manifest"]),
                "accepted",
                len(rows),
                flush=True,
            )
    (ROOT / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (ROOT / "rejected.json").write_text(
        json.dumps(rejected, indent=2), encoding="utf-8"
    )
    for split in ("train", "val", "test"):
        current = [r for r in rows if r["split"] == split]
        arrays = {
            name: np.lib.format.open_memmap(
                ROOT / f"{split}_{name}.npy",
                mode="w+",
                dtype="bool" if name == "valid" else "float32",
                shape=(
                    (len(current), 7, 128, 128)
                    if name == "x"
                    else (len(current), 128, 128)
                ),
            )
            for name in ("x", "z", "valid")
        }
        for i, row in enumerate(current):
            with np.load(row["file"]) as sample:
                for name in arrays:
                    arrays[name][i] = sample[name]
        for array in arrays.values():
            array.flush()
        print(
            split,
            len(current),
            "crops",
            len({r["car"] for r in current}),
            "cars",
            flush=True,
        )
    summary = dict(
        accepted=len(rows),
        rejected=len(rejected),
        split_crops={
            s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")
        },
        split_cars={
            s: len({r["car"] for r in rows if r["split"] == s})
            for s in ("train", "val", "test")
        },
        depth_policy="scanner PNG/1000, high confidence 2; shape losses normalize away scale",
        angle_labels_used=False,
    )
    (RUN / "cache_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
