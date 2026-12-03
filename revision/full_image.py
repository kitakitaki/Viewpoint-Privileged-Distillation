"""Final-only, native-image evaluation on all 400 fixed KITTI frames."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from revision.common import RUN, DATA, SEEDS, read, write, sha256
from revision.depth_metrics import measure, STANDARD
from revision.direct import paths, load_shape
from cache_v3_priors import crop, square
from train_depth_baseline import DepthNet
from depth_anything_v14 import load_depth, infer
from train_two_dataset_v3 import centre


@torch.no_grad()
def prepare(root):
    from revision.prepare import detector
    import prepare_kitti_real_evaluation as geometry
    geometry.DATA = DATA / "kitti/training"
    frames = read(RUN / "kitti/protocol.json")["frame_ids"]
    cache = root / "full_cache"
    cache.mkdir(parents=True, exist_ok=True)
    models, segmenter = {}, None
    records = []
    for number, frame in enumerate(frames):
        metadata = cache / f"{frame}.json"
        if metadata.exists():
            records.append(read(metadata))
            continue
        image = geometry.DATA / f"image_2/{frame}.png"
        rgb = np.asarray(Image.open(image).convert("RGB"))
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).cuda()
        points, uv = geometry.laser_points(frame, rgb.shape[:2])
        valid = points[:, 2] > .1
        reference = cache / f"{frame}_reference.npz"
        np.savez_compressed(reference, uv=uv[valid], depth=points[valid, 2].astype("float32"))
        if segmenter is None:
            segmenter = detector()
        detected = segmenter([tensor])[0]
        masks, boxes, scores = [], [], []
        for i, (label, score) in enumerate(zip(detected["labels"].tolist(), detected["scores"].tolist())):
            if label != 3 or score < .5:
                continue
            mask = detected["masks"][i, 0].cpu().numpy() >= .5
            if mask.sum() >= 1000:
                masks.append(mask)
                boxes.append(square(detected["boxes"][i].cpu().tolist()))
                scores.append(score)
        detection = cache / f"{frame}_detection.npz"
        np.savez_compressed(detection, boxes=np.asarray(boxes, dtype="int64").reshape(-1, 4),
                            scores=scores, **{f"mask{i}": mask for i, mask in enumerate(masks)})
        priors = {}
        for prior in ("weak", "da"):
            path = DATA / f"kitti/priors/{prior}/{frame}.npy"
            if not path.exists():
                path = cache / f"{frame}_{prior}.npy"
                if prior not in models:
                    if prior == "weak":
                        model = DepthNet(pretrained=False).cuda().eval()
                        model.load_state_dict(torch.load("runs/depth_baseline_v1/best.pt", map_location="cpu", weights_only=False)["model"])
                        models[prior] = model
                    else:
                        models[prior] = load_depth("vitb")
                if prior == "weak":
                    depth = models[prior](F.interpolate(tensor[None], (192, 640), mode="bilinear", align_corners=False))
                    depth = F.interpolate(depth, rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                else:
                    depth = infer(models[prior], image)
                np.save(path, depth)
            priors[prior] = str(path)
        record = dict(frame=frame, image=str(image), reference=str(reference), detection=str(detection),
                      priors=priors, reference_pixels=int(valid.sum()), detected_vehicles=len(masks))
        record["calibration"] = str(geometry.DATA / f"calib/{frame}.txt")
        record["lidar"] = str(geometry.DATA / f"velodyne/{frame}.bin")
        write(metadata, record)
        records.append(record)
        if number % 40 == 0:
            print("FULL_IMAGE_PREPARE", number, len(frames), flush=True)
    write(root / "full_image_inputs.json", dict(frames=records,
        input_sha256={p:sha256(p) for row in records for p in
            (row["image"], row["calibration"], row["lidar"], row["reference"],
             row["detection"], *row["priors"].values())}))
    del models, segmenter
    torch.cuda.empty_cache()
    return records


@torch.no_grad()
def compose(rgb, prior, detected, main, real, eta):
    """Use the deployment order, crop arithmetic and overlap policy verbatim."""
    final = prior.copy()
    assigned = np.zeros(prior.shape, dtype=bool)
    for i, box in enumerate(detected["boxes"]):
        mask = detected[f"mask{i}"]
        x = np.concatenate((crop(rgb, box).transpose(2, 0, 1).astype("float32") / 255,
                            crop(prior, box)[None] / 80,
                            crop(mask.astype("uint8"), box, True)[None].astype("float32")), 0)
        tensor = torch.from_numpy(x)[None].cuda()
        shape = (1-eta) * main(tensor) + eta * real(tensor)
        residual = (shape - centre(tensor[:, 3] * 80, tensor[:, 4]))[0].cpu().numpy()
        l, t, r, b = box
        patch = np.asarray(Image.fromarray(residual).resize((r-l, b-t), Image.Resampling.BILINEAR))
        x0, y0, x1, y1 = max(l, 0), max(t, 0), min(r, prior.shape[1]), min(b, prior.shape[0])
        inside = mask[y0:y1, x0:x1] & ~assigned[y0:y1, x0:x1]
        delta = patch[y0-t:y1-t, x0-l:x1-l].copy()
        if inside.any():
            delta -= delta[inside].mean()
            final[y0:y1, x0:x1][inside] = np.clip(prior[y0:y1, x0:x1][inside] + delta[inside], .1, 80)
            assigned[y0:y1, x0:x1] |= inside
    assert np.array_equal(final[~assigned], prior[~assigned])
    return final, assigned


@torch.no_grad()
def score(root, study, weights):
    inputs = prepare(root)
    for prior in ("weak", "da"):
        destination = root / f"full_image/{prior}"
        destination.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS:
            target = destination / f"real_seed{seed}.json"
            if target.exists():
                continue
            checkpoints = paths(study, prior, seed)
            main, real = [load_shape(checkpoints[k], prior) for k in ("angle", "real")]
            records, baseline = [], []
            for number, row in enumerate(inputs):
                rgb = np.asarray(Image.open(row["image"]).convert("RGB"))
                depth = np.load(row["priors"][prior])
                with np.load(row["detection"]) as detected:
                    final, assigned = compose(rgb, depth, detected, main, real, weights[prior])
                with np.load(row["reference"]) as reference:
                    uv, truth = reference["uv"], reference["depth"]
                for values, prediction in ((records, final), (baseline, depth)):
                    metrics = measure(np.clip(prediction[uv[:, 1], uv[:, 0]], .1, 80), truth)
                    values.append(dict(frame=row["frame"], reference_pixels=len(truth),
                        **{key:metrics[key] for key in STANDARD + ("absolute_mae_m",)},
                        refined_reference_pixels=int(assigned[uv[:, 1], uv[:, 0]].sum()),
                        refined_mask_pixels=int(assigned.sum()), background_unchanged=True))
                if number % 80 == 0:
                    print("FULL_IMAGE_SCORE", prior, seed, number, len(inputs), flush=True)
            write(target, records)
            if not (destination / "base.json").exists():
                write(destination / "base.json", baseline)
            del main, real
            torch.cuda.empty_cache()
