"""Vehicle-module ablations and a final-only full-image depth comparison."""

import argparse
import copy
import csv
from pathlib import Path
import shutil

import numpy as np
import torch

from revision.common import SEEDS, RUN, read, write, sha256
from revision import evaluate, full_image
from revision.direct import paths, load_shape
from revision.depth_metrics import measure, STANDARD, SHAPE, UNITS

SOURCES = ("revision/standard_evaluation.py", "revision/full_image.py",
           "revision/depth_metrics.py", "revision/evaluate.py", "revision/direct.py",
           "scripts/prepare_kitti_real_evaluation.py", "reproduction/predict.py")


def prepare(root, study, previous):
    root.mkdir(parents=True, exist_ok=True)
    weights = read(previous / "paper_tables.json")["fusion_weights_real"]
    protocol = root / "protocol.json"
    if not protocol.exists():
        folder = root / "source"
        folder.mkdir(exist_ok=True)
        for source in SOURCES:
            shutil.copyfile(source, folder / Path(source).name)
        write(protocol, dict(fusion_weights_real=weights, seeds=list(SEEDS), training_required=False,
            vehicle_scope="unchanged 540 observations and original sparse reference pixels; vehicle-equal metrics",
            full_image_scope="400 fixed frames; all unique nearest-z projected LiDAR pixels with 0.1<z<=80; image-equal metrics",
            full_image_deployment="all predicted cars; no GT matching; score>=0.5, mask>=1000; descending-score overlap assignment",
            predictions="metric depth, clipped to 0.1..80 m; no test-time scale alignment",
            delta="fraction with max(pred/gt,gt/pred)<1.25**k; strict inequality; k=1,2,3",
            full_image_methods=["base", "real"], vehicle_methods=list(evaluate.ALL),
            previous_record_sha256=sha256(previous / "paper_tables.json"),
            vehicle_manifest_sha256=sha256(RUN / "kitti/vehicles.json"),
            frame_protocol_sha256=sha256(RUN / "kitti/protocol.json"),
            source_hashes={p:sha256(p) for p in SOURCES},
            checkpoints={str(p):sha256(p) for prior in ("weak", "da") for seed in SEEDS
                         for p in paths(study, prior, seed).values()}))
    return weights


def vehicle(root, study, weights):
    for prior in ("weak", "da"):
        evaluate.score(prior, "kitti", "pred", list(evaluate.ALL), output_root=root,
            checkpoint_provider=lambda p,s:paths(study,p,s), model_loader=load_shape,
            fusion_weight=weights[prior], metric_function=measure)


def summary(records, metrics):
    result = dict(observations=len(records[0]), images=len({r["frame"] for r in records[0]}),
                  reference_pixels=sum(r["reference_pixels"] for r in records[0]))
    for metric in metrics:
        values = np.array([np.mean([r[metric] for r in rows]) for rows in records])
        result[metric] = dict(mean=float(values.mean()),
            sample_sd=float(values.std(ddof=1)) if len(values)>1 else None, per_seed=values.tolist())
    return result


def summarize(root, previous):
    old = read(previous / "paper_tables.json")
    data = copy.deepcopy(old)
    data.update(schema_version=4, protocol_sha256=sha256(root / "protocol.json"),
                previous_record_sha256=sha256(previous / "paper_tables.json"),
                vehicle_metrics=list(STANDARD + SHAPE), full_image={}, units=UNITS)
    sources = dict(old["sources"])
    parity = []
    for prior in ("weak", "da"):
        for method in evaluate.ALL:
            files = [root / f"evaluation/{prior}/kitti_pred/base.json"] if method=="base" else [
                root / f"evaluation/{prior}/kitti_pred/{method}_seed{s}.json" for s in SEEDS]
            values = [read(p) for p in files]
            for path in files:
                sources[str(path)] = sha256(path)
            current = summary(values, STANDARD + SHAPE)
            legacy = old["results"][prior]["kitti_pred"][method]
            for metric in SHAPE:
                difference = np.max(np.abs(np.array(current[metric]["per_seed"])-legacy[metric]["per_seed"]))
                parity.append(float(difference))
                assert difference < 1e-10, (prior, method, metric, difference)
            legacy.update(current)
            data["results"][prior]["kitti_pred"][method] = legacy
        data["full_image"][prior] = {}
        for method in ("base", "real"):
            files = [root / f"full_image/{prior}/base.json"] if method=="base" else [
                root / f"full_image/{prior}/real_seed{s}.json" for s in SEEDS]
            for path in files:
                sources[str(path)] = sha256(path)
            data["full_image"][prior][method] = summary([read(p) for p in files], STANDARD + ("absolute_mae_m",))
    data["sources"] = sources
    data["legacy_mae_max_abs_difference_m"] = max(parity)
    write(root / "paper_tables.json", data)
    for filename, scope in (("vehicle_metrics.csv", "vehicle"), ("full_image_metrics.csv", "full_image")):
        with (root / filename).open("w", encoding="utf-8", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["prior", "method", "metric", "mean", "sample_sd", "unit"])
            for prior in ("weak", "da"):
                methods = data["results"][prior]["kitti_pred"] if scope=="vehicle" else data["full_image"][prior]
                for method, result in methods.items():
                    for key in STANDARD + (SHAPE if scope=="vehicle" else ("absolute_mae_m",)):
                        out.writerow([prior,method,key,result[key]["mean"],result[key]["sample_sd"],UNITS[key]])
    print("STANDARD_METRICS_COMPLETE", data["legacy_mae_max_abs_difference_m"], flush=True)


def publish(root, target):
    shutil.copytree(root, target, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("full_cache", "*.npy", "*.npz", "*.pt", "__pycache__"))
    data = read(target / "paper_tables.json")
    origin = root.resolve()
    def location(path):
        path = Path(path).resolve()
        return (target.resolve()/path.relative_to(origin)).relative_to(Path.cwd()).as_posix() if path.is_relative_to(origin) else path.relative_to(Path.cwd()).as_posix()
    data["sources"] = {location(path):digest for path,digest in data["sources"].items()}
    assert all(sha256(path)==digest for path,digest in data["sources"].items())
    write(target / "paper_tables.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/standard_metrics_v21"))
    parser.add_argument("--study-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--previous-root", type=Path, default=Path("runs/selected_fusion_v20"))
    parser.add_argument("--stage", choices=("vehicle", "full", "report", "all"), default="all")
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    weights = prepare(args.run_root, args.study_root, args.previous_root)
    if args.stage in ("vehicle", "all"):
        vehicle(args.run_root, args.study_root, weights)
    if args.stage in ("full", "all"):
        full_image.score(args.run_root, args.study_root, weights)
    if args.stage in ("report", "all"):
        summarize(args.run_root, args.previous_root)
    if args.publish:
        publish(args.run_root, args.publish)


if __name__ == "__main__":
    main()
