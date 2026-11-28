"""Cache frozen DA-V2 Base priors without changing masks, labels or splits."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np
import torch

from angle_distill_v5 import GeometryData
from cache_v3_priors import crop
from depth_anything_v14 import ROOT, DATA, infer, load_depth, read, write
from evaluate_fused_refinement import crop_box


def protocol():
    path = ROOT / "protocol.json"
    if path.exists():
        return
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            Path("scripts/prepare_reprojected_real_v12.py"),
            Path("scripts/depth_anything_v14.py"),
        ]
    }
    write(
        path,
        dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            purpose="external general-depth comparison and matched refinement on a strong frozen prior",
            prior="official DA-V2 Metric Outdoor Base, input518 max_depth80, no test-GT scale/shift alignment",
            external_models=[
                "original DepthNet",
                "existing v12 whole-image refinement, seeds42/7/123",
                "DA-V2 metric Small",
                "DA-V2 metric Base",
            ],
            cohort="same fixed 627 cars/264 images/279410 points in v13; all models evaluated at recovered original-image laser pixels",
            primary_metrics=[
                "vehicle-instance equal absolute MAE/m",
                "vehicle-instance equal centered shape MAE/m",
            ],
            secondary=[
                "mean distance error/m",
                "AbsRel",
                "per-instance RMSE/m",
                "normalized shape MAE",
                "depth-order accuracy",
            ],
            strong_prior_recipe="zero-initialized additive shape residual preserving DA prior; same architecture and masks across arms",
            teachers=["B no angle", "D true alpha"],
            students=["direct", "B distill", "D distill"],
            real_adaptation=[
                "no auxiliary shape loss",
                "extra road relative shapes",
                "jointly reprojected real RGB-D relative shapes",
            ],
            seeds=[42, 7, 123],
            epochs=15,
            batch_primary=16,
            batch_auxiliary=8,
            learning_rate=0.0003,
            head_learning_rate=0.0001,
            KD_geometry_weight=0.1,
            affinity_weight=0.5,
            auxiliary_shape_weight=0.1,
            view_head_weight=0.05,
            fusion=0.25,
            shared_mean_offset="trained on DA road priors only, including zero initialization as validation candidate; shared/frozen between shape comparisons",
            selection="lowest Scene18 validation metric including epoch0; fusion .25 fixed from previous recipe; no KITTI training or tuning",
            virtual_scene_role="official DA metric training list contains Scene18 and Scene20; virtual figures are in-domain diagnostics",
            test_role="existing KITTI diagnostic cohort, no new independent cohort claim",
            source_hashes=hashes,
        ),
    )


@torch.no_grad()
def main():
    protocol()
    torch.set_num_threads(4)
    model = load_depth("vitb")
    for split in ("train", "val", "test"):
        target = DATA / "road" / f"{split}_x.npy"
        if target.with_suffix(".complete.json").exists():
            continue
        dataset = GeometryData(split)
        target.parent.mkdir(parents=True, exist_ok=True)
        array = np.lib.format.open_memmap(
            target, mode="w+", dtype="float32", shape=(len(dataset), 7, 128, 128)
        )
        groups = defaultdict(list)
        for i, row in enumerate(dataset.rows):
            groups[(row["scene"], int(row["frame"]))].append(i)
        for number, ((scene, frame), indices) in enumerate(groups.items(), 1):
            cache = DATA / "virtual_frames" / scene / f"{frame:05d}.npy"
            if cache.exists():
                prior = np.load(cache)
            else:
                prior = infer(
                    model,
                    f"data/vkitti2_selected/{scene}/clone/frames/rgb/Camera_0/rgb_{frame:05d}.jpg",
                )
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, prior)
            for i in indices:
                x, _, _, _ = dataset[i]
                x[3] = torch.from_numpy(crop(prior, crop_box(dataset.rows[i])) / 80)
                array[i] = x.numpy()
            if number % 50 == 0:
                array.flush()
                print("ROAD_CACHE", split, number, len(groups), flush=True)
        array.flush()
        del array
        write(
            target.with_suffix(".complete.json"),
            dict(
                split=split,
                vehicles=len(dataset),
                frames=len(groups),
                prior="DA-V2 metric Base native RGB infer518; same original crops/masks/GT",
                no_GT_alignment=True,
            ),
        )
    print("ROAD_CACHE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
