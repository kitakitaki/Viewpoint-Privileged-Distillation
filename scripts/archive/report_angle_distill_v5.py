"""Summarize completed experiments without selecting on test results."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("runs/angle_distill_v5")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    teachers = read(ROOT / "teacher_results.json")
    summary = {"teachers": {}, "students": []}
    for mode in ("B", "D"):
        summary["teachers"][mode] = {
            split: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "seeds": values,
            }
            for split in ("train", "val", "test")
            for values in [
                [
                    teachers[str(seed)][mode][split]["shape_mae_m"]
                    for seed in (42, 7, 123)
                ]
            ]
        }
    for folder in sorted(ROOT.glob("student_*")):
        path = folder / "history.jsonl"
        if not path.exists():
            continue
        history = [json.loads(line) for line in path.read_text().splitlines()]
        best = min(history, key=lambda r: r["shape_mae_m"])
        item = dict(
            model=folder.name,
            epochs=len(history),
            best_epoch=best["epoch"],
            validation=best["shape_mae_m"],
        )
        for split in ("test", "right"):
            if (folder / f"eval_{split}.json").exists():
                item[split] = read(folder / f"eval_{split}.json")["shape_mae_m"]
        summary["students"].append(item)
    (ROOT / "progress.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
