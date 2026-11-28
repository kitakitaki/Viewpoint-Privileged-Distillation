"""Check that the new cohort, synchronized papers and reviewed PDFs agree."""

import json
from pathlib import Path

from pypdf import PdfReader

from build_bilingual_paper import source_digest
from report_kitti_confirmation_v13 import ROOT, read, sha


def main():
    experiment = read(ROOT / "verification.json")
    assert experiment["verified"] and experiment["result_rule_passed"]
    assert experiment["final_analysis_sha256"] == sha(ROOT / "final_analysis.json")
    translation = read("manuscript/chinese/translation_check.json")
    assert translation["source_sha256"] == sha("manuscript/paper.tex")
    assert translation["translation_sha256"] == sha("manuscript/chinese/paper_zh.tex")
    assert translation["decimal_multisets_identical"]
    assert translation["equations_identical"] == 12
    reviews = read(ROOT / "paper_review/visual_review.json")
    assert reviews["passed"]
    pdfs = {}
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
        assert build["pdf_sha256"] == sha(pdf) == reviews[f"{language}_pdf_sha256"]
        assert source_digest(Path(main).resolve()) == build["source_sha256"]
        assert len(PdfReader(pdf).pages) == 5
        pdfs[language] = dict(path=pdf, pages=5, sha256=sha(pdf))
    for relative, digest in read(ROOT / "paper_before_v13/manifest.json").items():
        assert sha(ROOT / "paper_before_v13" / relative) == digest
    for path in (
        "manuscript/paper_zh.md",
        "manuscript/中文概述.md",
        str(ROOT / "实验报告_中文.md"),
    ):
        text = Path(path).read_text(encoding="utf-8")
        assert all(word in text for word in ("627", "0.310575"))
    assert not read("runs/automatic_shutdown/config.json")["enabled"]
    result = dict(
        verified=True,
        experiment=experiment,
        pdfs=pdfs,
        bilingual_equations=12,
        bilingual_tables=7,
        compile_warnings=0,
        rendered_visual_review=True,
        historical_papers_preserved=True,
        automatic_shutdown_enabled=False,
        new_training=False,
    )
    (ROOT / "delivery_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
