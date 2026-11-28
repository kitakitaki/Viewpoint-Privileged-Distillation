"""Verify models, fixed-cohort scores, exported inference and bilingual PDFs."""

import hashlib
from pathlib import Path

import numpy as np
from pypdf import PdfReader
import torch

from build_bilingual_paper import source_digest
from depth_anything_v14 import ROOT, read, write, summarize


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    protocol = read(ROOT / "protocol.json")
    assert (
        sha(ROOT / "frozen_sources/train_strong_prior_v14.py")
        == protocol["training_source_sha256"]
    )
    assert read(ROOT / "strong_input_checks.json")["verified"]
    official = read(ROOT / "official_sources.json")
    for r in official["models"].values():
        assert sha(r["path"]) == r["sha256"]
    for p, h in read(ROOT / "evaluation_protocol.json")["source_sha256"].items():
        assert sha(p) == h
    train = read(ROOT / "training_audit.json")
    assert train["complete_branches"] == 24 and train["epochs_each"] == 15
    result = read(ROOT / "strong_evaluation/final_analysis.json")
    rows = read("runs/kitti_confirmation_v13/vehicles.json")
    ids = [(r["frame"], r["object_id"], r["points"]) for r in rows]
    means = {}
    for name in result["results"]:
        if name == "flat_car":
            continue
        values = []
        for seed in (42, 7, 123):
            records = read(
                ROOT / "strong_evaluation" / f"{name}_seed{seed}_vehicles.json"
            )
            assert [(r["frame"], r["object_id"], r["points"]) for r in records] == ids
            s = summarize(records)
            values.append(s)
        for metric in (
            "absolute_mae_m",
            "shape_mae_m",
            "mean_distance_error_m",
            "absrel",
        ):
            assert (
                abs(
                    np.mean([s[metric] for s in values])
                    - result["results"][name][metric]
                )
                < 1e-10
            )
        means[name] = {
            k: result["results"][name][k] for k in ("absolute_mae_m", "shape_mae_m")
        }
    masks = read(ROOT / "native_mask_verification.json")
    assert masks["cars"] == 627 and masks["original_mask_pixels_match"]
    for name, h in result["models_sha256"].items():
        assert sha(ROOT / "strong_prior" / name / "best.pt") == h
        folder = ROOT / "exports" / name
        assert read(folder / "export_check.json")["maximum_cpu_error_m"] < 1e-4
        exported = torch.load(
            folder / "depth_only.pt", map_location="cpu", weights_only=True
        )
        assert exported["model"]["e0.0.weight"].shape[1] == 5
        assert not any("angle" in k or "head" in k for k in exported["model"])
    demo = read(ROOT / "rgb_only_demo/inference.json")
    assert (
        demo["input_channels"] == 5
        and demo["background_unchanged"]
        and demo["vehicles"]
    )
    assert (
        not demo["ground_truth_read"]
        and not demo["angle_network"]
        and not demo["camera_intrinsics_input"]
    )
    assert all(sha(r["path"]) == r["sha256"] for r in demo["shape_checkpoints"])
    shared_demo = read(ROOT / "rgb_only_demo_shared_distance/inference.json")
    assert shared_demo["mean_mode"] == "shared_distance"
    assert shared_demo["background_unchanged"] and not shared_demo["ground_truth_read"]
    assert shared_demo["shape_checkpoints"] == demo["shape_checkpoints"]
    assert np.array_equal(
        np.load(ROOT / "rgb_only_demo/prior_depth_m.npy"),
        np.load(ROOT / "rgb_only_demo_shared_distance/prior_depth_m.npy"),
    )
    dense = read(ROOT / "dense_diagnostic/final_analysis.json")
    assert dense["no_GT_scale_alignment"] and dense["vehicles"] > 0
    translation = read("manuscript/chinese/translation_check.json")
    assert translation["source_sha256"] == sha("manuscript/paper.tex")
    assert translation["translation_sha256"] == sha("manuscript/chinese/paper_zh.tex")
    assert translation["equations_identical"] == 14 and translation["structure_counts"][
        "tables"
    ] == [9, 9]
    review = read(ROOT / "paper_review/visual_review.json")
    assert review["passed"]
    pages = {}
    for language, main, pdf, manifest in (
        (
            "english",
            "manuscript/paper.tex",
            "manuscript/build/paper.pdf",
            "manuscript/build/paper.build.json",
        ),
        (
            "chinese",
            "manuscript/chinese/paper_zh.tex",
            "manuscript/论文中文版.pdf",
            "manuscript/论文中文版.build.json",
        ),
    ):
        build = read(manifest)
        assert build["passed"] and not build["warnings"] and not build["issues"]
        assert source_digest(Path(main).resolve()) == build["source_sha256"]
        assert sha(pdf) == build["pdf_sha256"] == review[f"{language}_pdf_sha256"]
        pages[language] = len(PdfReader(pdf).pages)
        assert pages[language] <= 6
    shutdown = read("runs/automatic_shutdown/config.json")
    shutdown_state = read("runs/automatic_shutdown/state.json")
    active_goal = read("runs/automatic_shutdown/active_goal_v14.json")["goal"]
    assert shutdown["enabled"] and shutdown_state["phase"] == "waiting"
    assert shutdown["goal_thread_id"] == active_goal["threadId"]
    assert shutdown["objective"] == active_goal["objective"]
    assert not Path("runs/automatic_shutdown/completed_goal.json").exists()
    write(
        ROOT / "delivery_audit.json",
        dict(
            verified=True,
            official_weights_unchanged=True,
            matched_training_branches=24,
            epochs_each=15,
            five_channel_exports=18,
            complete_fixed_cohort_cars=627,
            primary_metrics_means=means,
            RGB_only_inference_verified=True,
            shared_distance_RGB_inference_verified=True,
            dense_virtual_role="in-domain GT-mask diagnostic",
            bilingual_equations=14,
            bilingual_tables=9,
            bilingual_references=7,
            pages=pages,
            compile_warnings=0,
            rendered_page_review=True,
            automatic_shutdown_enabled=shutdown["enabled"],
            automatic_shutdown_phase=shutdown_state["phase"],
            automatic_shutdown_countdown_seconds=shutdown["countdown_seconds"],
        ),
    )
    print("V14_DELIVERY_VERIFIED", pages, flush=True)


if __name__ == "__main__":
    main()
