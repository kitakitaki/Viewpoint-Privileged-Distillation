"""Evidence for the manuscript review; archived experiments remain unchanged."""

import copy
import csv
import json
from pathlib import Path

import numpy as np

from revision.common import RUN, SEEDS, read, write, sha256

OUT = Path("runs/review_v16")


def evidence():
    teachers = {}
    sources = {}
    for prior in ("weak", "da"):
        teachers[prior] = {}
        for mode in ("B", "D"):
            scores = []
            for seed in SEEDS:
                folder = (Path("runs/angle_distill_v5") / f"teacher_{mode}_seed{seed}"
                          if prior == "weak" else
                          Path("runs/depth_anything_v14/strong_prior") / f"teacher{mode}_seed{seed}")
                path = folder / "history.jsonl"
                history = [json.loads(line) for line in path.read_text().splitlines()]
                best = min(history, key=lambda row: row["validation_shape_mae_m"])
                scores.append(dict(seed=seed, epoch=best["epoch"], shape_mae_m=best["validation_shape_mae_m"]))
                sources[str(path)] = sha256(path)
            values = [row["shape_mae_m"] for row in scores]
            teachers[prior][mode] = dict(per_seed=scores, mean=float(np.mean(values)),
                                        sample_sd=float(np.std(values, ddof=1)))
    geometry = read("runs/canonical_shape_v9/canonical_geometry.json")
    rows = read("data/realcar_v9/rows.json")
    rotations, roundtrips, reprojections = [], [], []
    for row in rows:
        pose = np.asarray(read(Path(row["rgb_path"]).with_suffix(".json"))["cameraPoseARFrame"]).reshape(4, 4)
        rotation = pose[:3, :3]
        rotations.append(float(abs(rotation.T @ rotation - np.eye(3)).max()))
        if not geometry["objects"][row["car"]]["eligible"]:
            continue
        # Transform actual measured camera points to scan world and back.
        with np.load(row["file"]) as saved:
            yy, xx = np.nonzero(saved["valid"])
            z = saved["z"][yy[:32], xx[:32]]
        from PIL import Image
        meta = read(Path(row["rgb_path"]).with_suffix(".json"))
        k = np.asarray(meta["intrinsics"]).reshape(3, 3).copy()
        with Image.open(row["rgb_path"]) as image:
            k[:2] *= image.width / 1920
        l, t, r, b = row["box"]
        u = l + (xx[:32] + .5) * (r-l) / 128 - .5
        v = t + (yy[:32] + .5) * (b-t) / 128 - .5
        p = np.stack(((u-k[0, 2])/k[0, 0], -(v-k[1, 2])/k[1, 1], -np.ones_like(u)), 1) * z[:, None]
        world = p @ rotation.T + pose[:3, 3]
        recovered = (world-pose[:3, 3]) @ rotation
        roundtrips.append(float(abs(p-recovered).max()))
        cv = recovered * [1, -1, -1]
        uv = (cv @ k.T)[:, :2] / cv[:, 2:]
        reprojections.append(float(abs(uv-np.stack((u, v), 1)).max()))
    excluded = [dict(car=car, usable_captures=obj["views"], reason="fewer than eight usable captures")
                for car, obj in geometry["objects"].items() if not obj["eligible"]]
    write(OUT / "review_evidence.json", dict(teachers=teachers, teacher_sources=sources,
        teacher_metric="Scene18 checkpoint-selection MAE on 128x128 crops; not native KITTI MAE",
        pose_field="cameraPoseARFrame", pose_direction="camera-to-common-scan-world",
        pose_source="released per-frame JSON; no COLMAP pose consumed by this pipeline",
        maximum_rotation_orthogonality_error=max(rotations),
        maximum_measured_point_roundtrip_m=max(roundtrips),
        maximum_source_reprojection_pixel_error=max(reprojections),
        pose_files=len(rows), measured_views_checked=len(roundtrips), excluded_cars=excluded,
        support_height="2nd percentile of pooled confidence-2 points inside predicted car masks; support proxy, not measured road ground",
        fusion_development_seed=42, confirmation_seeds=[7, 123]))


def summarize():
    """Use the corrected angle-free DA control, preserving the original record."""
    from revision.summarize import METRICS, paired
    record = copy.deepcopy(read(RUN / "paper_tables.json"))
    folder = OUT / "evaluation/da/kitti_pred"
    if not folder.exists():
        folder = RUN / "evaluation/da/kitti_pred"
    values = [read(folder / f"real_no_angle_seed{seed}.json") for seed in SEEDS]
    summary = copy.deepcopy(record["results"]["da"]["kitti_pred"]["real_no_angle"])
    for metric in METRICS:
        estimates = [float(np.mean([row[metric] for row in rows])) for rows in values]
        summary[metric] = dict(mean=float(np.mean(estimates)), sample_sd=float(np.std(estimates, ddof=1)), per_seed=estimates)
    summary["mask_mean_audit"] = dict(
        max_abs_shift_before_clip_m=max(abs(r["full_mask_mean_shift_before_clip_m"]) for rows in values for r in rows),
        max_abs_shift_after_clip_m=max(abs(r["full_mask_mean_shift_after_clip_m"]) for rows in values for r in rows),
        mean_abs_shift_after_clip_m=float(np.mean([abs(r["full_mask_mean_shift_after_clip_m"]) for rows in values for r in rows])),
        clipped_pixels=sum(r["clipped_mask_pixels"] for rows in values for r in rows))
    record["results"]["da"]["kitti_pred"]["real_no_angle"] = summary
    mapping = {r["frame"]: r["drive"] for r in read(RUN / "kitti_mapping_audit.json")["new_rows"]}
    groups = [mapping[r["frame"]] for r in values[0]]
    full = [read(RUN / f"evaluation/da/kitti_pred/real_seed{seed}.json") for seed in SEEDS]
    record["comparisons"]["da"]["kitti_pred"]["real_no_angle_to_real"] = paired(values, full, groups)
    for seed in SEEDS:
        path = folder / f"real_no_angle_seed{seed}.json"
        record["sources"].pop(str(RUN / f"evaluation/da/kitti_pred/real_no_angle_seed{seed}.json"), None)
        record["sources"][str(path)] = sha256(path)
    record["parent_record"] = dict(path=str(RUN / "paper_tables.json"), sha256=sha256(RUN / "paper_tables.json"))
    record["control_definition"] = "DA no-angle auxiliary uses teacherB, no road/auxiliary angle losses, and studentB fusion"
    write(OUT / "paper_tables.json", record)
    with (OUT / "per_seed_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prior", "condition", "method", "seed", *METRICS])
        for prior, conditions in record["results"].items():
            for condition, methods in conditions.items():
                for method, item in methods.items():
                    if method != "base":
                        for index, seed in enumerate(SEEDS):
                            writer.writerow([prior, condition, method, seed,
                                             *[item[m]["per_seed"][index] for m in METRICS]])


if __name__ == "__main__":
    evidence()
