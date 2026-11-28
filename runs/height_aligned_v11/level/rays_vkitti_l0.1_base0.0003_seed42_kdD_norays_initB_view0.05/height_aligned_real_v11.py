"""Remove camera-elevation depth components from real shape supervision."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import ray_shape_v8 as recipe
from angle_distill_v5 import GeometryData
from audit_canonical_geometry_v9 import road_poses, rotation
from train_two_dataset_v3 import centre

RUN = Path("runs/height_aligned_v11")
COORD = Path("data/canonical_shape_v9")
GEOMETRY = json.loads(
    Path("runs/canonical_shape_v9/canonical_geometry.json").read_text(encoding="utf-8")
)
ROAD_UP = None
CURRENT_LEVEL = True


class RoadData(Dataset):
    def __init__(self, split="train", relative=False):
        self.base = GeometryData(split)
        self.rows = self.base.rows
        self.relative = relative
        if relative:
            self.xyz = np.load(COORD / "road_train_coordinates.npy", mmap_mode="r")
            self.lengths = json.loads(
                Path("runs/realcar_shape_v8/road_metadata.json").read_text()
            )["training_vehicle_lengths"]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, z, v, _ = self.base[i]
        if self.relative:
            row = self.rows[i]
            length = self.lengths[f"{row['scene']}/{row['track_id']}"]
            up = float(ROAD_UP[i])
            vertical = torch.from_numpy(np.array(self.xyz[i, 1], dtype="float32"))
            z = centre((4.5 * z / length - up * vertical) / np.sqrt(1 - up * up), v)
        return x, z, v, i


class RealData(Dataset):
    def __init__(self, split="train"):
        root = Path(GEOMETRY["real_cache"])
        self.rows = [
            r
            for r in json.loads((root / "rows.json").read_text(encoding="utf-8"))
            if r["split"] == split
        ]
        self.indices = GEOMETRY["selected_indices"][split]
        self.x = np.load(root / f"{split}_x.npy", mmap_mode="r")
        self.z = np.load(root / f"{split}_z.npy", mmap_mode="r")
        self.v = np.load(COORD / f"real_{split}_valid.npy", mmap_mode="r")
        self.xyz = np.load(COORD / f"real_{split}_coordinates.npy", mmap_mode="r")
        self.poses = {}
        for i in self.indices:
            self.poses[i] = np.asarray(
                json.loads(
                    Path(self.rows[i]["rgb_path"]).with_suffix(".json").read_text()
                )["cameraPoseARFrame"]
            ).reshape(4, 4)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.rows[i]
        length = GEOMETRY["objects"][row["car"]]["length"]
        x = torch.from_numpy(np.array(self.x[i], dtype="float32"))
        z = torch.from_numpy(np.array(self.z[i], dtype="float32"))
        v = torch.from_numpy(np.array(self.v[i], dtype="float32"))
        target = 4.5 * centre(z, v) / length
        if CURRENT_LEVEL:
            up = -float(self.poses[i][1, 2])
            vertical = torch.from_numpy(np.array(self.xyz[i, 1], dtype="float32"))
            target = centre((target - up * vertical) / np.sqrt(1 - up * up), v)
        return x, target, v, index


def prepare():
    global ROAD_UP
    RUN.mkdir(exist_ok=True)
    data = GeometryData("train")
    poses = road_poses(data.rows)
    ROAD_UP = np.array(
        [
            -rotation(
                poses[(r["scene"], str(int(r["frame"])), str(int(r["track_id"])))],
                "zyx",
            )[2, 1]
            for r in data.rows
        ],
        dtype="float32",
    )
    real = RealData()
    labels = []
    real_up = []
    vertical_ratios = []
    for i in real.indices:
        row = real.rows[i]
        obj = GEOMETRY["objects"][row["car"]]
        pose = real.poses[i]
        basis = np.asarray(obj["basis_left_up_forward"])
        center = np.asarray(obj["world_reference_origin"]) + basis @ np.asarray(
            obj["center_local"]
        )
        f = (pose[:3, :3].T @ basis[:, 2]) * np.array([1, -1, -1])
        t = (pose[:3, :3].T @ (center - pose[:3, 3])) * np.array([1, -1, -1])
        yaw = np.arctan2(-f[2], f[0])
        bearing = np.arctan2(t[0], t[2])
        alpha = np.arctan2(np.sin(yaw - bearing), np.cos(yaw - bearing))
        labels.append(dict(car=row["car"], frame=row["frame"], alpha_rad=float(alpha)))
        up = -float(pose[1, 2])
        real_up.append(up)
        valid = real.v[i]
        q = real.xyz[i, 1][valid]
        z = real.z[i][valid] * 4.5 / obj["length"]
        vertical_ratios.append(float(np.std(up * q) / max(np.std(z), 1e-6)))
    evidence = dict(
        road_abs_vertical_projection_quantiles=np.quantile(
            abs(ROAD_UP), [0.1, 0.5, 0.9]
        ).tolist(),
        real_abs_vertical_projection_quantiles=np.quantile(
            abs(np.array(real_up)), [0.1, 0.5, 0.9]
        ).tolist(),
        real_vertical_component_relative_rms=np.quantile(
            vertical_ratios, [0.1, 0.5, 0.9]
        ).tolist(),
        real_training_images=len(real),
        real_training_cars=len({real.rows[i]["car"] for i in real.indices}),
        formula="q_horizontal = center(q_camera_Z - w_up * q_object_up) / sqrt(1 - w_up^2)",
        scope="training metadata only",
    )
    (RUN / "elevation_audit.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    print("ELEVATION", json.dumps(evidence), flush=True)
    for name in ("level", "raw"):
        folder = RUN / name
        folder.mkdir(exist_ok=True)
        (folder / "geometric_angles.json").write_text(
            json.dumps(dict(rows=labels), indent=2), encoding="utf-8"
        )
    return evidence


def main():
    global CURRENT_LEVEL
    torch.set_num_threads(4)
    evidence = prepare()
    recipe.RoadData = RoadData
    recipe.RealData = RealData
    protocol = dict(
        created_local="2026-11-26",
        purpose="test camera-elevation mismatch using a training-only geometric label transformation",
        elevation=evidence,
        seed=42,
        cases=["none", "vkitti_level", "real_raw", "real_level"],
        epochs=15,
        base_learning_rate=0.0003,
        relative_loss_weight=0.1,
        angle_head_weight=0.05,
        distillation_geometry=0.1,
        distillation_affinity=0.5,
        base_initialization="same original v5 B teacher",
        inference="RGB,D0/80,mask only; no elevation, angles, intrinsics, coordinates at inference",
        fusion="fixed .25 with original v5 angle student, inherited v8 coefficient, no new grid",
        selection="Scene18 only; KITTI and v8 views are reported diagnostic conditions; 30-deg-right and overcast remain reserved",
    )
    (RUN / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    results = []
    for source, level in (
        ("none", True),
        ("vkitti", True),
        ("real", False),
        ("real", True),
    ):
        CURRENT_LEVEL = level
        name = "level" if level else "raw"
        recipe.RUN = RUN / name
        result = recipe.train(
            seed=42,
            source=source,
            strength=0.1,
            epochs=15,
            base_rate=0.0003,
            distill=True,
            rays=False,
            initialize="B",
            angle_strength=0.05,
        )
        folder = recipe.RUN / result["tag"]
        shutil.copy2(__file__, folder / Path(__file__).name)
        for file in ("best.pt", "last.pt"):
            checkpoint = torch.load(
                folder / file, map_location="cpu", weights_only=False
            )
            checkpoint["auxiliary_depth_target"] = (
                "height-aligned horizontal depth" if level else "raw camera-Z depth"
            )
            torch.save(checkpoint, folder / file)
        results.append(dict(variant=name, **result))
        (RUN / "pilot_seed42.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
