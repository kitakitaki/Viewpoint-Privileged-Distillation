"""Collect the two paper tables from frozen, native-pixel evaluations."""

import csv
import hashlib
import json
from pathlib import Path

OUT = Path("runs/paper_consolidation")
KINDS = ("base", "direct", "student0", "student_angle", "real")
STRONG_NAMES = dict(base="DA_Base", direct="direct_preserve_mean",
                    student0="studentB_preserve_mean",
                    student_angle="studentD_preserve_mean", real="aux_real_preserve_mean")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    sources = [
        OUT / "weak_summary.json",
        Path("runs/depth_anything_v14/dense_diagnostic/final_analysis.json"),
        Path("runs/depth_anything_v14/strong_evaluation/final_analysis.json"),
        Path("runs/depth_anything_v14/external/final_analysis.json"),
    ]
    weak, dense, kitti, external = [read(p) for p in sources]
    results = {"resnet18": weak["results"], "da": {"dense": {}, "kitti": {}}}
    for kind in KINDS:
        results["da"]["dense"][kind] = dense["results"][STRONG_NAMES[kind]]
        results["da"]["kitti"][kind] = (
            external["vitb"] if kind == "base" else kitti["results"][STRONG_NAMES[kind]]
        )
    # Confirm that every reported method uses the original paired observations.
    checks = {}
    for split, counterpart in (
        ("dense", "runs/depth_anything_v14/dense_diagnostic/DA_vehicles.json"),
        ("kitti", "runs/depth_anything_v14/strong_evaluation/direct_preserve_mean_seed42_vehicles.json"),
    ):
        def identities(rows):
            return [(str(r["frame"]).lstrip("0") or "0", int(r["object_id"])) for r in rows]
        reference = identities(read(counterpart))
        for kind in KINDS:
            paths = [OUT / f"weak_{split}/base.json"] if kind == "base" else [
                OUT / f"weak_{split}/{kind}_seed{s}.json" for s in (42, 7, 123)
            ]
            for path in paths:
                assert identities(read(path)) == reference, path
        checks[split] = {"paired_observations": len(reference), "all_rows_identical": True}
    changes = {}
    for base in results:
        changes[base] = {}
        for split in ("dense", "kitti"):
            values = results[base][split]
            changes[base][split] = {
                "angle_vs_direct_percent": 100 * (1 - values["student_angle"]["shape_mae_m"] / values["direct"]["shape_mae_m"]),
                "angle_vs_zero_percent": 100 * (1 - values["student_angle"]["shape_mae_m"] / values["student0"]["shape_mae_m"]),
                "real_vs_angle_percent": 100 * (1 - values["real"]["shape_mae_m"] / values["student_angle"]["shape_mae_m"]),
            }
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    write(OUT / "paper_tables.json", dict(results=results, changes=changes,
          checks=checks, sources=provenance, seeds=[42, 7, 123],
          main_setting="no shared distance module; native-mask residual composition"))
    with (OUT / "paper_tables.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["baseline", "method", "Scene20_abs_MAE_m", "Scene20_shape_MAE_m",
                         "KITTI_abs_MAE_m", "KITTI_shape_MAE_m"])
        for base, splits in results.items():
            for kind in KINDS:
                writer.writerow([base, kind] + [
                    splits[split][kind][key] for split in ("dense", "kitti")
                    for key in ("absolute_mae_m", "shape_mae_m")
                ])
    print(json.dumps({"changes": changes, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
