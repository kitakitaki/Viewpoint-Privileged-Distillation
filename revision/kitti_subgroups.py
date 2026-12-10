"""Reaggregate the archived KITTI vehicle scores. Run python -m revision.kitti_subgroups."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from revision.common import RUN, SEEDS, read, sha256
from revision.depth_metrics import MAIN
from revision.summarize import identity, paired


SCORES = Path("runs/standard_metrics_v21")
# Raw drives underlying the five Virtual KITTI 2 clones in scene-number order.
CLONES = {
    "01": "2011_09_26_drive_0009_sync",
    "02": "2011_09_26_drive_0011_sync",
    "06": "2011_09_26_drive_0018_sync",
    "18": "2011_09_29_drive_0004_sync",
    "20": "2011_10_03_drive_0047_sync",
}
METRICS = (*MAIN, "mean_depth_mae_m")


def cohort_summary(frames, vehicles):
    return dict(frames=len(frames), drives=len(set(frames.values())),
                eligible_frames=len({v["frame"] for v in vehicles}),
                eligible_drives=len({v["drive"] for v in vehicles}),
                observations=len(vehicles), reference_pixels=sum(v["reference_pixels"] for v in vehicles))


def bin_scores(methods, indices):
    """Vehicle-equal means within each seed, then equal weight per seed."""
    return {
        method: {metric: float(np.mean([[seed[i][metric] for i in indices] for seed in rows]))
                 for metric in METRICS}
        for method, rows in methods.items()
    }


def compare(rows, indices, groups, control):
    first = [[seed[i] for i in indices] for seed in rows[control]]
    second = [[seed[i] for i in indices] for seed in rows["angle"]]
    result = paired(first, second, groups)
    differences = np.mean([[b["shape_mae_m"] - a["shape_mae_m"] for a, b in zip(x, y)]
                           for x, y in zip(first, second)], axis=0)
    result["vehicle_wins_losses_ties"] = [int((differences < 0).sum()), int((differences > 0).sum()),
                                          int((differences == 0).sum())]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kitti_subgroups/replayed.json"))
    output = parser.parse_args().output
    table_path = SCORES / "paper_tables.json"
    protocol_path = SCORES / "protocol.json"
    vehicle_path = RUN / "kitti/vehicles.json"
    frame_path = RUN / "kitti/protocol.json"
    mapping_path = RUN / "kitti_mapping_audit.json"
    source_paths = [table_path, protocol_path, vehicle_path, frame_path, mapping_path,
                    Path(__file__), Path("revision/summarize.py")]
    depth_manifest = Path("data/manifests/kitti_reference_depths.csv")
    source_paths.append(depth_manifest)
    protocol = read(protocol_path)
    tables = read(table_path)
    assert sha256(vehicle_path) == protocol["vehicle_manifest_sha256"]
    assert sha256(frame_path) == protocol["frame_protocol_sha256"]
    frames = {r["frame"]: r["drive"] for r in read(mapping_path)["new_rows"]}
    assert len(frames) == 400 and set(frames) == set(read(frame_path)["frame_ids"])
    with depth_manifest.open(encoding="utf-8", newline="") as stream:
        vehicles = [dict(frame=r["frame"], object_id=int(r["object_id"]), drive=frames[r["frame"]],
                         reference_pixels=int(r["reference_pixels"]), distance_m=float(r["distance_m"]))
                    for r in csv.DictReader(stream)]
    assert identity(vehicles) == identity(read(vehicle_path))
    assert all(np.isfinite(v["distance_m"]) and v["distance_m"] > 0 for v in vehicles)
    assert len({(v["frame"], v["object_id"]) for v in vehicles}) == len(vehicles) == 540
    clean_frames = {f: d for f, d in frames.items() if d not in CLONES.values()}
    counts = {}
    subgroups = {}
    for name, eligible_frames in (("original", frames), ("outside_clone_drives", clean_frames)):
        indices = [i for i, v in enumerate(vehicles) if v["frame"] in eligible_frames]
        counts[name] = cohort_summary(eligible_frames, [vehicles[i] for i in indices])
        subgroups[name] = indices
    assert (len(clean_frames), len(subgroups["outside_clone_drives"])) == (369, 520)

    results = {}
    for prior in ("weak", "da"):
        methods = {}
        for method in ("base", "real", "direct", "student0", "angle"):
            names = ["base.json"] if method == "base" else [f"{method}_seed{s}.json" for s in SEEDS]
            records = []
            for name in names:
                path = SCORES / "evaluation" / prior / "kitti_pred" / name
                assert sha256(path) == tables["sources"][path.as_posix()]
                score = read(path)
                assert identity(score) == identity(vehicles)
                source_paths.append(path)
                records.append(score)
            methods[method] = records
        results[prior] = {}
        for name, indices in subgroups.items():
            groups = [vehicles[i]["drive"] for i in indices]
            pairs = {control: compare(methods, indices, groups, control) for control in ("direct", "student0")}
            averages = bin_scores(methods, indices)
            if name == "original":
                for control, result in pairs.items():
                    archived = tables["comparisons"][prior]["kitti_pred"][control + "_to_angle"]
                    for key in archived:
                        np.testing.assert_allclose(result[key], archived[key], atol=1e-12, rtol=0)
                for method, metrics in averages.items():
                    for metric, mean in metrics.items():
                        archived = tables["results"][prior]["kitti_pred"][method][metric]["mean"]
                        np.testing.assert_allclose(mean, archived, atol=1e-12, rtol=0)
            bins = []
            for lower, upper in ((0, 10), (10, 20), (20, 40), (40, None)):
                members = [i for i in indices if vehicles[i]["distance_m"] >= lower
                           and (upper is None or vehicles[i]["distance_m"] < upper)]
                bins.append(dict(lower_m=lower, upper_exclusive_m=upper, n=len(members),
                                 drives=len({vehicles[i]["drive"] for i in members}),
                                 means=bin_scores(methods, members) if members else {}))
            assert sum(b["n"] for b in bins) == len(indices)
            results[prior][name] = dict(means=averages, angle_minus_control=pairs, distance_bins=bins)
    sources = {p.resolve().relative_to(Path.cwd()).as_posix(): sha256(p) for p in source_paths}
    summary = dict(seeds=list(SEEDS), clone_drives=CLONES, cohorts=counts, results=results, sources=sources)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(output, counts)


if __name__ == "__main__":
    main()
