# Project guidance

- Research topic: vehicle depth shape, viewpoint-privileged distillation, and 3DRealCar RGB-D transfer for CCC 2027.
- The user manually edits `manuscript/chinese/paper_zh.tex`. Preserve their edits; do not regenerate this file from the English manuscript.
- English source: `manuscript/paper.tex`. Chinese overview: `manuscript/中文概述.md`. Reading explanation: `docs/explanations/`.
- Start with `README.md`, `scripts/README.md`, and `runs/README.md` for final model and experiment locations.
- Preserve fixed data splits, evaluation pixels, original result JSON/JSONL, and frozen source snapshots. Tables depend on the saved source hashes.
- Keep code readable. Run research commands from this project root using the existing `sdc-depth` Python environment.
- Public reproduction starts with `reproduce.py` and `docs/reproduction/REPRODUCE.md`. New training runs belong in an independent workspace; do not rerun training against the archived `runs/` records in the source checkout.
- `scripts/archive/` contains historical orchestration and paper-rewriting tools. Do not run these against the current manuscript.
- The previous completion-triggered shutdown request has already finished. Do not schedule shutdown without a new explicit request.
