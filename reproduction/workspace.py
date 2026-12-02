"""Create new experiment directories without inheriting historical completion flags."""

import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

REPO = Path(__file__).resolve().parents[1]
METADATA = (
    "data/manifests/frames.csv",
    "data/manifests/vehicles.csv",
    "runs/angle_distill_v5/frozen_selection.json",
    "runs/realcar_shape_v8/road_metadata.json",
    "runs/canonical_shape_v9/canonical_geometry.json",
    "runs/canonical_shape_v9/road_geometry_audit.json",
    "runs/height_aligned_v11/raw/geometric_angles.json",
    "runs/height_aligned_v11/level/geometric_angles.json",
    "runs/revision_v15/kitti/protocol.json",
    "runs/revision_v15/audit_sources/train_mapping.txt",
    "runs/revision_v15/audit_sources/train_rand.txt",
    "runs/revision_v15/audit_sources/readme.txt",
    "runs/direct_v18/reference_validation.json",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def portable(value):
    """Convert recorded project-relative Windows paths, leaving prose untouched."""
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    if isinstance(value, str) and re.match(r"^(data|runs|scripts|third_party)[\\/]", value):
        return value.replace("\\", "/")
    return value


def initialize(target):
    target = Path(target).resolve()
    if target == REPO:
        raise ValueError("Use a separate workspace, e.g. --workspace workspaces/paper")
    if any(target.is_relative_to(REPO / folder)
           for folder in ("scripts", "reproduction", "revision", "third_party")):
        raise ValueError("Place the workspace outside the source directories.")
    if (target / "reproduction-workspace.json").exists():
        return target
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Workspace must initially be empty: {target}")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO / "scripts", target / "scripts",
                    ignore=shutil.ignore_patterns("archive", "__pycache__",
                        "build_bilingual_paper.py", "build_chinese_reading_copy.py",
                        "report_strong_prior_v14.py", "audit_research_delivery_v12.py"))
    shutil.copytree(REPO / "reproduction", target / "reproduction",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "revision", target / "revision",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "third_party", target / "third_party",
                    ignore=shutil.ignore_patterns("__pycache__", "assets"))
    copied = {}
    for name in METADATA:
        source, destination = REPO / name, target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            metadata = portable(read(source))
            if name == "runs/revision_v15/kitti/protocol.json":
                metadata.pop("frozen_existing_checkpoints", None)
                metadata["selection_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            write(destination, metadata)
        elif source.suffix == ".csv":
            with source.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            with destination.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(portable(rows))
        else:
            shutil.copyfile(source, destination)
        copied[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    # These are data-selection/geometry annotations, not pretrained models.
    selection = portable(read(REPO / "runs/canonical_shape_v9/cached_selection.json"))
    write(target / "runs/reproduction/realcar_selection.json", selection)
    write(target / "runs/reproduction/expected_realcar_rows.json",
          portable(read(REPO / "data/realcar_v9/rows.json")))
    write(target / "runs/reproduction/expected_kitti_rows.json",
          portable(read(REPO / "runs/kitti_confirmation_v13/vehicles.json")))
    frames = read(REPO / "runs/kitti_confirmation_v13/protocol.json")["frame_ids"]
    write(target / "runs/kitti_confirmation_v13/protocol.json", dict(
        frame_ids=frames, purpose="Reproduce the fixed paper cohort with newly trained weights",
        original_protocol="runs/kitti_confirmation_v13/protocol.json in the source checkout",
    ))
    write(target / "reproduction-workspace.json", dict(
        schema_version=1, metadata_source_hashes=copied,
        source_checkout=str(REPO), seeds=[42, 7, 123],
        raw_realcar_captures=len(selection["frames_manifest"]),
        evaluation_frames=len(frames), historical_completion_markers_copied=False,
    ))
    return target
