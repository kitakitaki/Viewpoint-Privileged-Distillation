"""Report seed SDs and paired intervals without treating pixels as replicates."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

from revision.common import RUN, SEEDS, read, write, sha256
from revision.evaluate import MAIN, ALL

METRICS = ("absolute_mae_m", "shape_mae_m", "mean_depth_mae_m")


def identity(rows):
    return [(r["frame"], r["object_id"], r["reference_pixels"]) for r in rows]


def paired(first, second, groups):
    """Second minus first; bootstrap paired seeds and independent scene clusters."""
    assert all(identity(a) == identity(b) for a, b in zip(first, second))
    delta = np.array([[b["shape_mae_m"]-a["shape_mae_m"] for a, b in zip(x, y)]
                      for x, y in zip(first, second)])
    seed_delta = delta.mean(1)
    margin = float(t.ppf(.975, len(seed_delta)-1) * seed_delta.std(ddof=1) / np.sqrt(len(seed_delta)))
    names = sorted(set(groups))
    sums = np.array([[row[np.array(groups) == group].sum() for group in names] for row in delta])
    counts = np.array([groups.count(group) for group in names])
    rng = np.random.default_rng(15015)
    draws = []
    for _ in range(20):
        seeds = rng.integers(len(first), size=(500, len(first)))
        clusters = rng.integers(len(names), size=(500, len(names)))
        value = sums[seeds[:, :, None], clusters[:, None, :]].sum((1, 2))
        draws.extend((value / (len(first) * counts[clusters].sum(1))).tolist())
    return dict(difference_m=float(seed_delta.mean()), per_seed_difference_m=seed_delta.tolist(),
        seed_paired_t_interval_95_m=(seed_delta.mean() + np.array([-margin, margin])).tolist(),
        seed_and_cluster_bootstrap_interval_95_m=np.percentile(draws, [2.5, 97.5]).tolist(),
        improved_seeds=int((seed_delta < 0).sum()), seeds=len(first), clusters=len(names),
        bootstrap_draws=len(draws), bootstrap_seed=15015,
        relative_reduction_percent=float(-100 * delta.mean() / np.mean([[r["shape_mae_m"] for r in rows] for rows in first])))


def main():
    mapping = {r["frame"]: r["drive"] for r in read(RUN / "kitti_mapping_audit.json")["new_rows"]}
    results, comparisons, sources, seed_rows, all_records = {}, {}, {}, [], {}
    for prior in ("weak", "da"):
        results[prior], comparisons[prior], all_records[prior] = {}, {}, {}
        for split, source in (("kitti", "pred"), ("scene20", "pred"), ("scene20", "gt")):
            condition = split + "_" + source
            folder = RUN / f"evaluation/{prior}/{condition}"
            results[prior][condition], all_records[prior][condition] = {}, {}
            methods = ALL if split == "kitti" else MAIN
            reference = None
            for method in methods:
                paths = [folder / "base.json"] if method == "base" else [folder / f"{method}_seed{seed}.json" for seed in SEEDS]
                values = [read(path) for path in paths]
                for path in paths:
                    sources[str(path)] = sha256(path)
                for rows in values:
                    if reference is None:
                        reference = identity(rows)
                    assert identity(rows) == reference, (prior, condition, method)
                all_records[prior][condition][method] = values
                summary = dict(observations=len(values[0]), images=len({r["frame"] for r in values[0]}),
                    reference_pixels=sum(r["reference_pixels"] for r in values[0]), seeds=1 if method == "base" else list(SEEDS))
                for metric in METRICS:
                    estimates = np.array([np.mean([r[metric] for r in rows]) for rows in values])
                    summary[metric] = dict(mean=float(estimates.mean()),
                        sample_sd=float(estimates.std(ddof=1)) if len(estimates) > 1 else None,
                        per_seed=estimates.tolist())
                if method != "base":
                    for i, seed in enumerate(SEEDS):
                        seed_rows.append(dict(prior=prior, condition=condition, method=method, seed=seed,
                            **{metric: summary[metric]["per_seed"][i] for metric in METRICS}))
                    summary["mask_mean_audit"] = dict(
                        max_abs_shift_before_clip_m=max(abs(r["full_mask_mean_shift_before_clip_m"]) for rows in values for r in rows),
                        max_abs_shift_after_clip_m=max(abs(r["full_mask_mean_shift_after_clip_m"]) for rows in values for r in rows),
                        mean_abs_shift_after_clip_m=float(np.mean([abs(r["full_mask_mean_shift_after_clip_m"]) for rows in values for r in rows])),
                        clipped_pixels=sum(r["clipped_mask_pixels"] for rows in values for r in rows))
                results[prior][condition][method] = summary
            pairs = [("direct", "angle"), ("student0", "angle"), ("angle", "real")]
            if split == "kitti":
                pairs += [("aux_none", "real"), ("aux_road", "real"), ("raw", "real"), ("real_no_angle", "real")]
            groups = [mapping[r["frame"]] if split == "kitti" else str(int(r["frame"]) // 20)
                      for r in values[0]]
            comparisons[prior][condition] = {a + "_to_" + b:
                paired(all_records[prior][condition][a], all_records[prior][condition][b], groups)
                for a, b in pairs}
        gt, pred = all_records[prior]["scene20_gt"], all_records[prior]["scene20_pred"]
        rows = pred["angle"][0]
        groups = [str(int(r["frame"]) // 20) for r in rows]
        comparisons[prior]["mask_source_gt_to_pred"] = {
            method: paired(gt[method], pred[method], groups) for method in MAIN if method != "base"}
    write(RUN / "paper_tables.json", dict(schema_version=2, results=results, comparisons=comparisons,
        seeds=list(SEEDS), metrics=list(METRICS), sources=sources,
        primary="new KITTI cohort; predicted Mask R-CNN masks; audited disjoint raw drives",
        scene20="paired GT/predicted-mask diagnostic; DA released metric training overlaps772/837 exact selected frames",
        dispersion="sample standard deviation across three refiner seeds, ddof1; frozen prior is one checkpoint",
        paired_inference="paired seed t interval with df2; 10000 paired seed-and-drive bootstrap draws for KITTI; 20-frame temporal blocks for Scene20",
        mask_source="same frozen COCO Mask R-CNN on both datasets; Scene20 mask control uses common matched observations/reference pixels",
        shared_distance=False, fusion=.25))
    columns = ["prior", "condition", "method", "seed", *METRICS]
    with (RUN / "per_seed_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(seed_rows)
    with (RUN / "paper_tables.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["prior", "condition", "method", "metric", "mean_m", "sample_SD_m"])
        for prior, conditions in results.items():
            for condition, methods in conditions.items():
                for method, metrics in methods.items():
                    for metric in METRICS:
                        writer.writerow([prior, condition, method, metric, metrics[metric]["mean"], metrics[metric]["sample_sd"]])
    for prior in results:
        print(prior, {name: result["shape_mae_m"] for name, result in results[prior]["kitti_pred"].items()}, flush=True)


if __name__ == "__main__":
    main()
