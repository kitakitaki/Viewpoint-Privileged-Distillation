"""Paper training stages, reusing the original model and loss implementations."""

from collections import defaultdict
from pathlib import Path
import sys

# Every task runs with its independent workspace as cwd.
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path("scripts").resolve()))

from reproduction.workspace import read, write

SEEDS = (42, 7, 123)


def raw_realcar():
    import cache_realcar_v7
    sys.argv = ["cache_realcar_v7.py", "--root", "data/realcar_v9",
                "--run", "runs/reproduction/raw_cache",
                "--selection-run", "runs/reproduction"]
    cache_realcar_v7.main()
    rows = read("data/realcar_v9/rows.json")
    expected = read("runs/reproduction/expected_realcar_rows.json")
    identities = lambda items: [(r["car"], r["frame"], r["split"]) for r in items]
    if identities(rows) != identities(expected):
        raise ValueError("Regenerated real-car ROI identities differ from the fixed manifest.")


def real_geometry():
    """Recreate arrays from the released, visually checked geometry annotations."""
    import numpy as np
    import prepare_canonical_shape_v9 as original

    output = Path("data/canonical_shape_v9")
    output.mkdir(parents=True, exist_ok=True)
    original.road_targets()
    geometry = read("runs/canonical_shape_v9/canonical_geometry.json")
    rows = read("data/realcar_v9/rows.json")
    for split in ("train", "val", "test"):
        current = [r for r in rows if r["split"] == split]
        valid = np.lib.format.open_memmap(output / f"real_{split}_valid.npy",
                    mode="w+", dtype="bool", shape=(len(current), 128, 128))
        coordinates = np.lib.format.open_memmap(output / f"real_{split}_coordinates.npy",
                    mode="w+", dtype="float32", shape=(len(current), 3, 128, 128))
        valid[:] = False
        coordinates[:] = 0
        for index, row in enumerate(current):
            obj = geometry["objects"][row["car"]]
            if "length" not in obj:
                continue
            xyz, clean = geometry_target(row, obj)
            coordinates[index] = xyz
            valid[index] = clean
        valid.flush()
        coordinates.flush()
        print("GEOMETRY", split, len(current), flush=True)


def geometry_target(row, obj):
    """Project a scan crop using the published body frame and ground cutoff."""
    import numpy as np
    from audit_realcar_geometry_v7 import cloud
    points, _ = cloud(row)
    basis = np.asarray(obj["basis_left_up_forward"])
    center = np.asarray(obj["center_local"])
    local = (points - np.asarray(obj["world_reference_origin"])) @ basis
    extent = np.array([obj["width"], obj["height"], obj["length"]])
    lo, hi = center - extent / 2, center + extent / 2
    keep = ((points[:, 1] > obj["floor_y"] + .08)
            & (local[:, 0] >= lo[0] - .1) & (local[:, 0] <= hi[0] + .1)
            & (local[:, 2] >= lo[2] - .1) & (local[:, 2] <= hi[2] + .1))
    with np.load(row["file"]) as sample:
        original_valid = sample["valid"]
    clean = np.zeros_like(original_valid)
    clean[original_valid] = keep
    xyz = np.zeros((128, 128, 3), dtype="float32")
    xyz[original_valid] = 4.5 / obj["length"] * (local - center)
    return xyz.transpose(2, 0, 1) * clean[None], clean


def weak_teachers():
    import torch
    import angle_distill_v5 as recipe
    torch.set_num_threads(4)
    recipe.RUN.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for mode in ("B", "D"):
            recipe.reproduce_one(mode, seed)


def weak_students():
    import torch
    import angle_distill_v5 as recipe
    from train_feature_distill_v5 import train
    torch.set_num_threads(4)
    for seed in SEEDS:
        recipe.train_student("baseline", 0., seed, initialize="B", augment=True)
        for mode in ("B", "D"):
            train(mode, seed, feature_strength=.5, strength=.1,
                  initialize="B", warped=True)


def weak_real():
    import torch
    import height_aligned_real_v11 as height
    import ray_shape_v8 as recipe
    from train_reprojected_real_v12 import ReprojectedData
    torch.set_num_threads(4)
    root = Path("runs/reprojected_real_v12")
    root.mkdir(parents=True, exist_ok=True)
    height.prepare()
    write(root / "geometric_angles.json",
          read("runs/height_aligned_v11/level/geometric_angles.json"))
    recipe.RUN, recipe.RoadData, recipe.RealData = root, height.RoadData, ReprojectedData
    for seed in SEEDS:
        for source in ("none", "vkitti", "real"):
            current = (Path("runs/height_aligned_v11/level")
                       if seed == 42 and source in ("none", "vkitti") else root)
            current.mkdir(parents=True, exist_ok=True)
            write(current / "geometric_angles.json",
                  read("runs/height_aligned_v11/level/geometric_angles.json"))
            recipe.RUN = current
            recipe.train(seed=seed, source=source, strength=.1, epochs=15,
                         base_rate=.0003, distill=True, rays=False,
                         initialize="B", angle_strength=.05)


def prepare_kitti():
    import kitti_confirmation_v13
    kitti_confirmation_v13.prepare()
    actual = read("runs/kitti_confirmation_v13/vehicles.json")
    expected = read("runs/reproduction/expected_kitti_rows.json")
    identities = lambda rows: [(r["frame"], r["object_id"], r["points"]) for r in rows]
    if identities(actual) != identities(expected):
        raise ValueError("KITTI vehicle/reference-pixel selection differs from the fixed paper cohort.")


def kitti_priors():
    import numpy as np
    from PIL import Image
    import torch
    from torch.nn import functional as F
    from train_depth_baseline import DepthNet
    from depth_anything_v14 import load_depth, infer, metrics, reference_pixels, summarize
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    rows = read("runs/kitti_confirmation_v13/vehicles.json")
    frames = sorted({r["frame"] for r in rows})
    weak = DepthNet(pretrained=False).cuda().eval()
    weak.load_state_dict(torch.load("runs/depth_baseline_v1/best.pt",
                                   map_location="cpu", weights_only=False)["model"])
    with torch.no_grad():
        for frame in frames:
            source = f"data/kitti_confirmation_v13/training/image_2/{frame}.png"
            rgb = np.asarray(Image.open(source).convert("RGB"), dtype="float32") / 255
            x = torch.from_numpy(rgb.transpose(2, 0, 1))[None].cuda()
            depth = F.interpolate(weak(F.interpolate(x, size=(192, 640),
                       mode="bilinear", align_corners=False)), size=rgb.shape[:2],
                       mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            target = Path(f"data/depth_anything_v14/kitti/current/{frame}.npy")
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, depth)
    del weak
    strong = load_depth("vitb")
    for frame in frames:
        target = Path(f"data/depth_anything_v14/kitti/vitb/{frame}.npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        depth = infer(strong, f"data/kitti_confirmation_v13/training/image_2/{frame}.png")
        np.save(target, depth)
    records = []
    for row in rows:
        with np.load(row["file"]) as sample:
            uv = reference_pixels(row, sample)
            prior = np.load(f"data/depth_anything_v14/kitti/vitb/{row['frame']}.npy")
            records.append(dict(frame=row["frame"], object_id=row["object_id"],
                points=row["points"],
                **metrics(prior[uv[:, 1], uv[:, 0]], sample["point_depth_m"], sample["pairs"])))
    write("runs/depth_anything_v14/external/vitb_vehicles.json", records)
    write("runs/depth_anything_v14/external/final_analysis.json", {"vitb": summarize(records)})


def main():
    task = sys.argv[1]
    functions = dict(raw_realcar=raw_realcar, real_geometry=real_geometry,
                     weak_teachers=weak_teachers, weak_students=weak_students,
                     weak_real=weak_real, prepare_kitti=prepare_kitti, kitti_priors=kitti_priors)
    functions[task]()


if __name__ == "__main__":
    main()
