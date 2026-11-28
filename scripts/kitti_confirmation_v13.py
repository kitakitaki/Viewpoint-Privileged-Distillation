"""Prospective evaluation of frozen v12 models on 400 additional KITTI frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np

import fetch_kitti_real_evaluation as remote
import prepare_kitti_real_evaluation as preparation
import evaluate_kitti_real_transfer as evaluation
from fusion_student_v12 import candidate_folder, load_student
from fusion_student_v8 import base_folder

ROOT = Path("runs/kitti_confirmation_v13")
DATA = Path("data/kitti_confirmation_v13")
OLD = Path("runs/kitti_real_evaluation")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def protocol():
    ROOT.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    path = ROOT / "protocol.json"
    if path.exists():
        return read(path)
    old = {int(i) for i in read(OLD / "protocol.json")["frame_ids"]}
    rng = np.random.default_rng(20261126)
    ids = []
    for group in np.array_split(np.arange(7481), 20):
        available = [i for i in group if int(i) not in old]
        ids.extend(rng.choice(available, size=20, replace=False).tolist())
    assert len(set(ids)) == 400 and not set(ids) & old
    models = {}
    for seed in (42, 7, 123):
        for source in ("base", "none", "vkitti", "real"):
            folder = (
                base_folder(seed)
                if source == "base"
                else candidate_folder(seed, source)
            )
            checkpoint = folder / "best.pt"
            models[f"{source}_seed{seed}"] = dict(
                checkpoint=str(checkpoint),
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
    p = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="prospective larger-cohort confirmation of the frozen v12 real-road shape gain",
        frame_selection="20 random frames per each of 20 index strata; seed 20261126; original 80 frame IDs excluded; selection before reading new images or labels",
        frame_ids=[f"{i:06d}" for i in sorted(ids)],
        original_frames_excluded=len(old),
        models=models,
        training_or_parameter_changes=False,
        coefficient=0.25,
        sources=["base", "none", "vkitti", "real"],
        seeds=[42, 7, 123],
        main_metric="instance-equal centered shape MAE at measured car laser points, averaged over three training seeds",
        uncertainty="5000 image-cluster paired bootstrap draws; original scoring implementation",
        secondary=["normalized shape MAE", "depth-order accuracy"],
        confirmation_rule="real mean lower than no-auxiliary and extra-road controls, at least 2/3 improved seeds per control, paired 95% image-cluster interval upper bound below zero for both",
        cohort="unchanged: GT Car, truncation<=.5, occlusion<=2, box height>=40; predicted car score>=.5, mask area>=1000, IoU>=.5; at least 30 visible car laser pixels",
        reference="same 3D-box membership, minimum-depth z-buffer and ground exclusion as original 80-frame audit",
        inference="RGB, frozen D0 and predicted mask only; no labels, depth or calibration supplied to refiners",
        original_result="runs/reprojected_real_v12/kitti_diagnostic/final_analysis.json",
    )
    write("protocol.json", p)
    return p


def fetch(p):
    probes = read(OLD / "download_probe.json")
    sizes = {r["archive"]: int(r["content_range"].split("/")[-1]) for r in probes}
    tasks = []
    for archive, directory, suffix in (
        ("data_object_image_2.zip", "image_2", ".png"),
        ("data_object_velodyne.zip", "velodyne", ".bin"),
        ("data_object_calib.zip", "calib", ".txt"),
        ("data_object_label_2.zip", "label_2", ".txt"),
    ):
        with zipfile.ZipFile(remote.RemoteZip(archive, sizes[archive])) as source:
            for frame in p["frame_ids"]:
                name = f"training/{directory}/{frame}{suffix}"
                info = source.getinfo(name)
                target = DATA / name
                if target.exists() and target.stat().st_size == info.file_size:
                    continue
                tasks.append(
                    dict(
                        archive=archive,
                        name=name,
                        offset=info.header_offset,
                        compressed=info.compress_size,
                        size=info.file_size,
                        method=info.compress_type,
                        crc=info.CRC,
                        archive_size=sizes[archive],
                    )
                )
    print(
        "DOWNLOAD",
        json.dumps(
            dict(
                frames=400,
                missing_members=len(tasks),
                compressed_MB=sum(t["compressed"] for t in tasks) / 1e6,
            )
        ),
        flush=True,
    )

    def member(item):
        start = item["offset"]
        end = min(
            item["archive_size"] - 1,
            start + 30 + len(item["name"].encode()) + 256 + item["compressed"],
        )
        block = remote.get_range(remote.BASE + item["archive"], start, end)
        n, extra = struct.unpack_from("<HH", block, 26)
        begin = 30 + n + extra
        compressed = block[begin : begin + item["compressed"]]
        body = zlib.decompress(compressed, -15) if item["method"] == 8 else compressed
        assert len(body) == item["size"] and zlib.crc32(body) == item["crc"]
        target = DATA / item["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(member, tasks), 1):
            if i % 100 == 0 or i == len(tasks):
                print("downloaded", i, len(tasks), flush=True)
    write(
        "download_complete.json",
        dict(frames=400, crc_verified=True, old_frame_overlap=0),
    )


def prepare():
    preparation.RUN, preparation.DATA = ROOT, DATA / "training"
    preparation.main(cache_root=DATA / "rois")


def score(p):
    for record in p["models"].values():
        assert (
            hashlib.sha256(Path(record["checkpoint"]).read_bytes()).hexdigest()
            == record["sha256"]
        )
    evaluation.RUN, evaluation.FusedStudent = ROOT, load_student
    original = evaluation.score
    evaluation.score = lambda seed, source: original(
        seed,
        source,
        model_selection="Frozen v12 before prospectively sampled 400-frame confirmation; no training or tuning",
    )
    evaluation.main()
    result = read(ROOT / "final_analysis.json")
    passed = all(
        result["comparisons"][s]["relative_shape_reduction"] > 0
        and result["comparisons"][s]["real_improved_seeds"] >= 2
        and result["comparisons"][s]["image_cluster_interval_95_m"][1] < 0
        for s in ("none", "vkitti")
    )
    write(
        "confirmation_decision.json",
        dict(
            preregistered_rule=p["confirmation_rule"],
            passed=passed,
            observations=read(ROOT / "cache_summary.json"),
            comparisons=result["comparisons"],
            no_parameter_changes=True,
        ),
    )
    print("CONFIRMATION_DECISION", passed, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["all", "fetch", "prepare", "score"], default="all", nargs="?"
    )
    args = parser.parse_args()
    p = protocol()
    if args.stage in ("all", "fetch"):
        fetch(p)
    if args.stage in ("all", "prepare"):
        prepare()
    if args.stage in ("all", "score"):
        score(p)


if __name__ == "__main__":
    main()
