"""Check objective requirements against actual data, models, results and PDFs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from pypdf import PdfReader

from build_bilingual_paper import source_digest

ROOT = Path("runs/reprojected_real_v12")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    evidence = {}
    depth = read("runs/two_dataset_v3/depth_audit.json")
    best = [min((h for h in r["hypotheses"] if h["median_relative_reprojection_error"] is not None), key=lambda h: h["median_relative_reprojection_error"]) for r in depth]
    assert all(r["representation"] == "Z" for r in best)
    geo = read("runs/canonical_shape_v9/canonical_geometry.json")
    assert geo["front_sign_verified"]
    raw_rows = read(Path(geo["real_cache"]) / "rows.json")
    cars = {split: {r["car"] for r in raw_rows if r["split"] == split} for split in ("train", "val", "test")}
    assert not cars["train"] & (cars["val"] | cars["test"])
    checks = read(ROOT / "implementation_checks.json")
    assert checks["training_source_hashes_match"] and not checks["held_out_car_leakage"]
    assert checks["maximum_measured_coordinate_discrepancy"] < 2e-6
    evidence["depth_and_view_audit"] = dict(passed=True, depth_samples=len(depth), best_Z_samples=sum(h["representation"] == "Z" for h in best), camera_geometry="confidence-filtered measured camera Z, pose-derived angles, front signs checked; scale-free targets", evidence=["runs/two_dataset_v3/depth_audit.json", "runs/canonical_shape_v9/canonical_geometry.json", str(ROOT / "implementation_checks.json")])
    old = read("runs/realcar_shape_v8/real_geometry.json")
    rows = read("data/reprojected_real_v12/rows.json")
    coverage = read(ROOT / "training_alignment_audit.json")
    assert len(rows) == 466 > len(old["selected_indices"]["train"])
    assert len({r["car"] for r in rows}) == 18
    assert min(coverage["real_angle_bin_counts"]) == 23 and max(coverage["real_angle_bin_counts"]) == 42
    evidence["expanded_real_coverage"] = dict(passed=True, earlier_views=434, final_views=466, final_cars=18, all_16_bins_populated=True)
    pretrain = read("runs/realcar_transfer_v7/cascade_summary.json")
    assert {r["source"] for r in pretrain} == {"real", "vkitti"}
    assert any("student" in r["model"] for r in pretrain)
    training = read(ROOT / "confirmation_training_audit.json")
    assert len(training) == 9 and all(r["final_epoch"] == 15 for r in training)
    for r in training:
        assert sha(Path(r["folder"]) / "best.pt") == r["best_sha256"]
    evidence["matched_pretraining_and_road_adaptation"] = dict(passed=True, pretraining_and_adaptation_records=len(pretrain), final_matched_branches=9, epochs_each=15, negative_experiments_retained=True)

    kitti = read(ROOT / "kitti_diagnostic/final_analysis.json")
    means = {}
    for source in ("base", "none", "vkitti", "real"):
        values = []
        for seed in (42, 7, 123):
            summary = read(ROOT / f"kitti_diagnostic/{source}_seed{seed}_scores.json")
            records = read(ROOT / f"kitti_diagnostic/{source}_seed{seed}_vehicles.json")
            assert summary["cars"] == len(records) == 119
            assert summary["frames"] == 53 and summary["laser_points"] == 50250
            assert abs(summary["shape_mae_m"] - np.mean([r["shape_mae_m"] for r in records])) < 1e-10
            values.append(summary["shape_mae_m"])
        means[source] = float(np.mean(values))
        assert abs(means[source] - kitti["results"][source]["mean_shape_mae_m"]) < 1e-12
    for source in ("base", "none", "vkitti"):
        c = kitti["comparisons"][source]
        assert c["real_improved_seeds"] == 3 and c["image_cluster_interval_95_m"][1] < 0
    virtual = read(ROOT / "final_analysis.json")["results"]
    assert len(virtual) == 6
    assert all(virtual[s]["metrics"]["real"]["mean_shape_mae_m"] > virtual[s]["metrics"]["none"]["mean_shape_mae_m"] for s in virtual if s != "val")
    evidence["reproducible_real_road_benefit"] = dict(passed=True, measured_KITTI_means_m=means, improved_training_seeds=3, matched_controls=["none", "vkitti"], virtual_negative_controls_preserved=True, scope="measured car shape on the previously reported KITTI diagnostic, not a universal full-image-depth gain")

    for seed in (42, 7, 123):
        for source in ("none", "vkitti", "real"):
            folder = ROOT / "frozen_fusion" / f"{source}_seed{seed}"
            export = read(folder / "export_check.json")
            assert export["max_export_error_m"] == 0 and export["max_reload_error_m"] == 0
            saved = torch.load(folder / "depth_only.pt", map_location="cpu", weights_only=True)
            assert saved["input_channels"] == 5 and saved["coefficient"] == .25
            assert saved["model"]["base.e0.0.weight"].shape[1] == saved["model"]["extra.e0.0.weight"].shape[1] == 5
            assert not any("head" in k for k in saved["model"])
    demo = read(ROOT / "rgb_only_demo/inference.json")
    assert demo["background_unchanged"] and not demo["ground_truth_read"] and not demo["angle_network"]
    assert not demo["shape_training_checkpoints_loaded"] and sha(demo["shape_checkpoint"]) == demo["shape_checkpoint_sha256"]
    for i in range(1, len(demo["vehicles"]) + 1):
        with np.load(ROOT / "rgb_only_demo" / f"vehicle_{i:02d}.npz") as f:
            assert np.allclose(f["fused_shape_m"], .75 * f["original_shape_m"] + .25 * f["real_branch_shape_m"])
    evidence["export_and_RGB_inference"] = dict(passed=True, exported_models=9, inputs=["RGB", "D0/80", "mask"], standalone_export_loaded=True, background_unchanged=True)

    translation = read("manuscript/chinese/translation_check.json")
    assert translation["source_sha256"] == sha("manuscript/paper.tex")
    assert translation["translation_sha256"] == sha("manuscript/chinese/paper_zh.tex")
    assert translation["decimal_multisets_identical"] and translation["official_class_unchanged"]
    pages = {}
    for main_tex, pdf, manifest in (("manuscript/paper.tex", "manuscript/build/paper.pdf", "manuscript/build/paper.build.json"), ("manuscript/chinese/paper_zh.tex", "manuscript/论文中文版.pdf", "manuscript/论文中文版.build.json")):
        build = read(manifest)
        assert build["passed"] and not build["warnings"] and not build["issues"]
        assert sha(pdf) == build["pdf_sha256"]
        assert source_digest(Path(main_tex).resolve()) == build["source_sha256"]
        pages[pdf] = len(PdfReader(pdf).pages)
    for path in ("manuscript/paper_zh.md", "manuscript/中文概述.md", "docs/history/STAGE_REPORTS.md", str(ROOT / "实验报告_中文.md"), str(ROOT / "README_reproduce_中文.md")):
        assert Path(path).stat().st_size > 100
    review = read(ROOT / "paper_review/visual_review.json")
    assert review["english_pdf_sha256"] == sha("manuscript/build/paper.pdf")
    assert review["chinese_pdf_sha256"] == sha("manuscript/论文中文版.pdf")
    assert review["passed"]
    evidence["bilingual_paper_reports_and_reproduction"] = dict(passed=True, equations=translation["equations_identical"], tables=translation["structure_counts"]["tables"][0], references=translation["structure_counts"]["references"][0], pages=pages, compile_warnings=0, rendered_visual_review=True)
    output = dict(objective="Integrate verified 3DRealCar shape into the teacher/angle-free-student workflow, expand coverage, iterate matched pretraining and road adaptation, obtain repeatable real-data gains, synchronize bilingual paper and stage reports", requirements=evidence, all_requirements_verified=all(r["passed"] for r in evidence.values()), important_result_scope="KITTI sparse measured-car shape improves in all seeds; virtual-road and predicted-mask mixed results remain reported")
    (ROOT / "delivery_audit.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
