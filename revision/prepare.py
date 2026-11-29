"""Prepare matched predicted-mask road cohorts without changing archived data."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights

from revision.common import RUN, DATA, read, write
from cache_v3_priors import square
from evaluate_fused_refinement import crop_box
from reproduction.downloads import extract_zip_members, KITTI_BASE, download_file


def fetch(archives=None):
    ids = read(RUN / "kitti/protocol.json")["frame_ids"]
    for kind, suffix in (("calib", ".txt"), ("label_2", ".txt"),
                         ("image_2", ".png"), ("velodyne", ".bin")):
        mapping = {f"training/{kind}/{frame}{suffix}": DATA / "kitti/training" / kind / f"{frame}{suffix}" for frame in ids}
        source = KITTI_BASE + f"data_object_{kind}.zip"
        if archives is not None:
            source = Path(archives) / f"data_object_{kind}.zip"
        elif kind in ("calib", "label_2"):
            local = DATA / "kitti/archives" / f"data_object_{kind}.zip"
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.exists():
                download_file(source, local)
            source = local
        extract_zip_members(source, mapping, workers=6)
        print("FETCH", kind, len(mapping), flush=True)


def detector():
    return maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT).cuda().eval()


@torch.no_grad()
def virtual():
    from angle_distill_v5 import GeometryData
    data = GeometryData("test")
    grouped = defaultdict(list)
    for row in data.rows:
        grouped[int(row["frame"])].append(row)
    model = detector()
    records, counts = [], []
    destination = DATA / "scene20"
    destination.mkdir(parents=True, exist_ok=True)
    for fi, (frame, rows) in enumerate(sorted(grouped.items()), 1):
        file = destination / f"{frame:05d}.npz"
        metadata = file.with_suffix(".json")
        if metadata.exists():
            saved = read(metadata)
            records.extend(saved["rows"])
            counts.append(saved["counts"])
            continue
        base = Path("data/vkitti2_selected/Scene20/clone/frames")
        rgb = np.array(Image.open(base / f"rgb/Camera_0/rgb_{frame:05d}.jpg").convert("RGB"))
        truth = np.array(Image.open(base / f"instanceSegmentation/Camera_0/instancegt_{frame:05d}.png"))
        depth = np.array(Image.open(base / f"depth/Camera_0/depth_{frame:05d}.png"), dtype="float32") / 100
        result = model([torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).cuda()])[0]
        masks, current, used = {}, [], set()
        for j, (label, score) in enumerate(zip(result["labels"].tolist(), result["scores"].tolist())):
            if label != 3 or score < .5:
                continue
            mask = result["masks"][j, 0].cpu().numpy() >= .5
            if mask.sum() < 1000:
                continue
            matches = []
            for row in rows:
                object_id = int(row["track_id"])
                if object_id in used:
                    continue
                gt = truth == object_id + 1
                overlap = np.count_nonzero(gt & mask) / max(1, np.count_nonzero(gt | mask))
                matches.append((overlap, object_id, row))
            if not matches:
                continue
            overlap, object_id, row = max(matches, key=lambda item: item[0])
            if overlap < .5:
                continue
            valid = mask & (truth == object_id + 1) & (depth > .1) & (depth <= 80)
            if valid.sum() < 1000:
                continue
            used.add(object_id)
            masks[str(object_id)] = mask
            current.append(dict(frame=f"{frame:05d}", object_id=object_id,
                box=square(result["boxes"][j].cpu().tolist()), gt_box=crop_box(row),
                mask_pixels=int(mask.sum()), reference_pixels=int(valid.sum()),
                mask_iou=overlap, detector_score=score, cache=str(file)))
        np.savez_compressed(file, **masks)
        count = dict(frame=f"{frame:05d}", eligible_gt=len(rows), matched=len(current))
        write(metadata, dict(rows=current, counts=count))
        records.extend(current)
        counts.append(count)
        if fi % 40 == 0:
            print("SCENE20_PRED_MASKS", fi, len(grouped), len(records), flush=True)
    records.sort(key=lambda r: (r["frame"], r["object_id"]))
    write(RUN / "scene20/vehicles.json", records)
    write(RUN / "scene20/cohort.json", dict(frames=len(grouped),
        images_with_matches=len({r["frame"] for r in records}), observations=len(records),
        eligible_gt=len(data), matching="one-to-one mask IoU>=0.5; COCO car score>=0.5; mask area>=1000; common visible valid pixels>=1000",
        scoring="same GT-visible AND predicted-mask reference pixels for predicted/GT-mask inputs",
        mean_matched_iou=float(np.mean([r["mask_iou"] for r in records])), frames_detail=counts))
    print("SCENE20_COMPLETE", len(records), flush=True)


@torch.no_grad()
def kitti():
    import prepare_kitti_real_evaluation as original
    original.DATA = DATA / "kitti/training"
    ids = read(RUN / "kitti/protocol.json")["frame_ids"]
    model = detector()
    records, counts = [], []
    destination = DATA / "kitti/references"
    destination.mkdir(parents=True, exist_ok=True)
    for fi, frame in enumerate(ids, 1):
        metadata = destination / f"{frame}.json"
        if metadata.exists():
            saved = read(metadata)
            records.extend(saved["rows"])
            counts.append(saved["counts"])
            continue
        rgb = np.array(Image.open(original.DATA / f"image_2/{frame}.png").convert("RGB"))
        result = model([torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).cuda()])[0]
        labels = original.labels(frame)
        points, uv = original.laser_points(frame, rgb.shape[:2])
        used, current = set(), []
        for j, (label, score) in enumerate(zip(result["labels"].tolist(), result["scores"].tolist())):
            if label != 3 or score < .5:
                continue
            mask = result["masks"][j, 0].cpu().numpy() >= .5
            if mask.sum() < 1000:
                continue
            box = result["boxes"][j].cpu().tolist()
            matches = [(original.iou(box, t["box"]), t) for t in labels if t["index"] not in used]
            if not matches:
                continue
            overlap, truth = max(matches, key=lambda pair: pair[0])
            if overlap < .5:
                continue
            keep = original.inside_car(points, truth) & mask[uv[:, 1], uv[:, 0]]
            if keep.sum() < 30:
                continue
            used.add(truth["index"])
            file = destination / f"{frame}_{truth['index']:02d}.npz"
            np.savez_compressed(file, native_mask=mask, uv=uv[keep], depth=points[keep, 2].astype("float32"))
            current.append(dict(frame=frame, object_id=truth["index"], box=square(box),
                mask_pixels=int(mask.sum()), reference_pixels=int(keep.sum()),
                detector_score=score, box_iou=overlap, cache=str(file)))
        count = dict(frame=frame, eligible_labels=len(labels), matched=len(current))
        write(metadata, dict(rows=current, counts=count))
        records.extend(current)
        counts.append(count)
        if fi % 40 == 0:
            print("KITTI_PRED_MASKS", fi, len(ids), len(records), flush=True)
    records.sort(key=lambda r: (r["frame"], r["object_id"]))
    write(RUN / "kitti/vehicles.json", records)
    write(RUN / "kitti/cohort.json", dict(selected_frames=len(ids),
        images_with_matches=len({r["frame"] for r in records}), observations=len(records),
        reference_points=sum(r["reference_pixels"] for r in records), frame_details=counts,
        detector="frozen torchvision COCO Mask R-CNN ResNet50-FPN; class3 score0.5 area1000",
        reference_policy="unchanged original 3D box, ground exclusion and nearest-depth z-buffer; at least30 points"))
    print("KITTI_COMPLETE", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "virtual", "kitti"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    {"fetch": fetch, "virtual": virtual, "kitti": kitti}[args.stage]()
