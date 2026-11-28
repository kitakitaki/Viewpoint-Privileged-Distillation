"""Check the English/Chinese equations, numbers, structure and official class."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def main():
    root = Path("manuscript")
    english, chinese = root / "paper.tex", root / "chinese/paper_zh.tex"
    texts = [
        p.read_text(encoding="utf-8").split(r"\begin{document}", 1)[1]
        for p in (english, chinese)
    ]
    equations = [
        [
            re.sub(r"\s+", "", e)
            for e in re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}", t, re.S)
        ]
        for t in texts
    ]
    assert equations[0] == equations[1], "Translated equations differ"
    patterns = dict(
        sections=r"\\section\{",
        subsections=r"\\subsection\{",
        tables=r"\\begin\{table\}",
        figures=r"\\begin\{figure\*?\}",
        references=r"\\bibitem\{",
    )
    counts = {k: [len(re.findall(p, t)) for t in texts] for k, p in patterns.items()}
    assert all(a == b for a, b in counts.values()), counts
    decimals = [Counter(re.findall(r"(?<!\d)\d+\.\d+", t)) for t in texts]
    assert decimals[0] == decimals[1], (
        decimals[0] - decimals[1],
        decimals[1] - decimals[0],
    )
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert (
        len(
            {
                digest(p)
                for p in (
                    Path(".template-seed/cccconf.cls"),
                    root / "cccconf.cls",
                    root / "chinese/cccconf.cls",
                )
            }
        )
        == 1
    )
    result = dict(
        source="../paper.tex",
        translation="paper_zh.tex",
        source_sha256=digest(english),
        translation_sha256=digest(chinese),
        equations_identical=len(equations[0]),
        structure_counts=counts,
        decimal_multisets_identical=True,
        decimal_occurrences=sum(decimals[0].values()),
        official_class_unchanged=True,
    )
    (root / "chinese/translation_check.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
