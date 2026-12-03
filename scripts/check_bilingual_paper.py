"""Check the English/Chinese equations, numbers, structure and official class."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def active_text(text):
    """Ignore LaTeX comments while retaining escaped percent signs."""
    return re.sub(r"(?<!\\)%[^\n]*", "", text)


def table_values(text):
    tables = {}
    for block in re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", text, re.S):
        label = re.search(r"\\label\{([^}]+)\}", block)[1]
        body = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", block, re.S)[1]
        body = re.sub(r"\\shortstack\{([^}]+)\}", lambda m:m[1].replace(r"\\", " "), body)
        rows = []
        for line in body.split(r"\\"):
            cells = [cell.strip() for cell in line.replace(r"\hline", "").split("&")]
            values = [number for cell in cells for number in re.findall(r"\d+\.\d+", cell)]
            if len(values) >= 2:
                rows.append(values)
        tables[label] = rows
    return tables


def bibliography(text):
    entries = re.findall(
        r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})",
        text, re.S,
    )
    return {key: re.sub(r"\s+", "", body) for key, body in entries}


def first_citations(text):
    return list(dict.fromkeys(
        key.strip()
        for group in re.findall(r"\\cite\{([^}]+)\}", text)
        for key in group.split(",")
    ))


def first_float_references(text, kind):
    """Check body mentions, excluding captions and other float contents."""
    blocks = re.findall(
        r"\\begin\{" + kind + r"\*?\}.*?\\end\{" + kind + r"\*?\}",
        text, re.S,
    )
    declared = [re.search(r"\\label\{([^}]+)\}", block)[1] for block in blocks]
    body = re.sub(
        r"\\begin\{(?:figure|table)\*?\}.*?\\end\{(?:figure|table)\*?\}",
        "", text, flags=re.S,
    )
    mentioned = list(dict.fromkeys(
        key for key in re.findall(r"\\ref\{([^}]+)\}", body) if key in declared
    ))
    assert mentioned == declared, (kind, "First body mentions out of order", mentioned, declared)
    return mentioned


def main():
    root = Path("manuscript")
    english, chinese = root / "paper.tex", root / "chinese/paper_zh.tex"
    texts = []
    for path in (english, chinese):
        source = path.read_text(encoding="utf-8")
        source = re.sub(r"\\input\{(tables/[^}]+)\}",
                        lambda m: (path.parent / m[1]).read_text(encoding="utf-8"), source)
        texts.append(active_text(source).split(r"\begin{document}", 1)[1])
    equations = [
        [
            re.sub(r"\s+", "", e)
            for e in re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}", t, re.S)
        ]
        for t in texts
    ]
    assert equations[0] == equations[1], "Translated equations differ"
    displays = [[re.sub(r"\s+", "", value)
                 for value in re.findall(r"\\\[(.*?)\\\]", text, re.S)]
                for text in texts]
    assert displays[0] == displays[1], "Unnumbered display equations differ"
    patterns = dict(
        sections=r"\\section\{",
        subsections=r"\\subsection\{",
        tables=r"\\begin\{table\*?\}",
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
    # Compare each table in place, so a swapped number cannot pass a global count.
    tables = [table_values(t) for t in texts]
    assert tables[0] == tables[1], "Table values or row order differ"
    records_path = Path("runs/standard_metrics_v21/paper_tables.json")
    if not records_path.exists():
        records_path = Path("runs/selected_fusion_v20/paper_tables.json")
    if not records_path.exists():
        records_path = Path("runs/direct_v18/paper_tables.json")
    if not records_path.exists():
        records_path = Path("runs/residual_v17/paper_tables.json")
    if not records_path.exists():
        records_path = Path("runs/review_v16/paper_tables.json")
    if not records_path.exists():
        records_path = Path("runs/revision_v15/paper_tables.json")
    records = json.loads(records_path.read_text(encoding="utf-8"))
    standard = "full_image" in records
    columns = (("abs_rel", 5), ("rmse_m", 4), ("delta1", 5), ("shape_mae_m", 4)) if standard else (
        ("absolute_mae_m", 3), ("shape_mae_m", 4), ("mean_depth_mae_m", 3))
    main_methods = ("base", "direct", "student0", "angle", "real")
    def formatted(value, digits):
        numbers = [f'{value["mean"]:.{digits}f}']
        if value["sample_sd"] is not None:
            numbers.append(f'{value["sample_sd"]:.{digits}f}')
        return numbers
    for label, base in (("tab:weak-main", "weak"), ("tab:strong-main", "da")):
        expected = []
        for kind in main_methods:
            row = []
            scores = records["results"][base]["kitti_pred"][kind]
            for metric, digits in columns:
                row += formatted(scores[metric], digits)
            expected.append(row)
        assert tables[0][label] == expected, f"Table differs from experiment record: {label}"
    expected = []
    for base in ("weak", "da"):
        for kind in main_methods[1:]:
            row = []
            for source in ("gt", "pred"):
                row += formatted(records["results"][base]["scene20_"+source][kind]["shape_mae_m"], 4)
            expected.append(row)
    assert tables[0]["tab:mask-source"] == expected
    expected = []
    controls = ("angle", "aux_none", "aux_road", "raw", "real_no_angle", "real")
    if standard:
        for base in ("weak", "da"):
            for kind in controls:
                expected.append([n for metric,digits in columns for n in formatted(records["results"][base]["kitti_pred"][kind][metric],digits)])
    else:
        for kind in controls:
            expected.append([n for base in ("weak", "da") for n in formatted(records["results"][base]["kitti_pred"][kind]["shape_mae_m"],4)])
    assert tables[0]["tab:aux-controls"] == expected
    if standard:
        expected = [[n for metric,digits in columns[:3] for n in formatted(records["full_image"][base][kind][metric],digits)]
                    for base in ("weak","da") for kind in ("base","real")]
        assert tables[0]["tab:full-image"] == expected

    references = [bibliography(t) for t in texts]
    assert references[0] == references[1], "Bibliography entries differ"
    citation_orders = [first_citations(t) for t in texts]
    assert citation_orders[0] == citation_orders[1], "First citation order differs between languages"
    for entries, order in zip(references, citation_orders):
        assert list(entries) == order, "Bibliography is not ordered by first citation"
    float_orders = [{kind: first_float_references(t, kind) for kind in ("figure", "table")}
                    for t in texts]
    assert float_orders[0] == float_orders[1], "First figure/table mentions differ between languages"
    figures = []
    keyword_counts = []
    for text in texts:
        labels = re.findall(r"\\label\{([^}]+)\}", text)
        assert len(labels) == len(set(labels)), "Duplicate labels"
        used_labels = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", text)
        assert set(used_labels) <= set(labels), "Unresolved labels"
        used_citations = {key for group in re.findall(r"\\cite\{([^}]+)\}", text)
                          for key in group.split(",")}
        assert used_citations == set(references[0]), "Unused or unresolved bibliography entries"
        items = {}
        for block in re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", text, re.S):
            label = re.search(r"\\label\{([^}]+)\}", block)[1]
            paths = re.findall(r"\\(?:includegraphics(?:\[[^]]*\])?|input)\{([^}]+)\}", block)
            names = [re.sub(r"_(en|zh)(?=\.)", "", Path(path).name) for path in paths]
            items[label] = names[0] if len(names) == 1 else names
        figures.append(items)
        keywords = re.search(r"\\keywords\{([^}]+)\}", text)[1]
        keyword_counts.append(len(re.split(r"[,，]", keywords)))
    assert figures[0] == figures[1], "Figures refer to different experiments"
    assert keyword_counts[0] == keyword_counts[1], "Keyword counts differ"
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
        display_equations_identical=len(displays[0]),
        structure_counts=counts,
        decimal_multisets_identical=True,
        decimal_occurrences=sum(decimals[0].values()),
        official_class_unchanged=True,
        comments_ignored=True,
        table_numeric_cells_identical=sum(len(row) for rows in tables[0].values() for row in rows),
        tables_match_experiment_records=True,
        experiment_record_sha256=digest(records_path),
        bibliography_entries_identical=len(references[0]),
        bibliography_first_citation_order=citation_orders[0],
        figure_table_first_mention_order=float_orders[0],
        figure_correspondence=figures[0],
        keyword_counts=keyword_counts,
        labels_and_citations_resolved=True,
    )
    (root / "chinese/translation_check.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
