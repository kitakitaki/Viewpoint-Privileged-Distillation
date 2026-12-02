# Reproduction and audited-experiment validation

## Matched residual study: 2026-12-02

- Completed thirty new ResNet-18-prior refiner runs: paired teachers, direct and
  two distilled students, plus five auxiliary settings, each with three seeds
  and fifteen epochs. Whole-image priors and DA residual checkpoints stayed fixed.
- Recomputed weak-prior native KITTI and both Scene20 mask conditions. The current
  record contains 102 per-vehicle metric files; their archived hashes, eight frozen
  training-source snapshots and four fixed cohort/manifests were verified in a
  clean export of the staged checkout.
- All five packaging tests pass in that checkout. Current table replay, independent
  workspace creation and the complete `run current --dry-run` succeed without data
  or model files. No pretrained/refiner weight files are included as Git objects.
- Synthetic forward/backward checks pass. A five-channel deployment model matches
  angle-free seven-channel training inference after a nonzero residual update.
- Refreshed RGB-only weak-prior inference on frame 000107 preserves every background
  pixel exactly. The DA illustration reuses outputs with verified unchanged weights.
- Bilingual checks match sixteen numbered equations, seven unnumbered displays,
  110 numeric table cells, five figures and eleven references. Both eight-page PDFs
  compile without warnings and were rendered for visual inspection.
- Current results and paired uncertainty: `runs/residual_v17/paper_tables.json`.
  Per-seed CSV, teacher evidence and the Chinese report are in the same directory.
  The earlier validation record below is retained as provenance.

## Cohort and mask protocol

Validated on 2026-11-29 with Python 3.10, PyTorch 2.5.1, torchvision 0.20.1,
CUDA 12.1 and an NVIDIA RTX 4060 Laptop GPU.

- All twelve new controls completed 15 epochs: two priors, raw scans and removal
  of angle-label supervision, with seeds 42/7/123. Original main checkpoints were
  held fixed. Best states were selected on Scene18 before new KITTI scoring.
- The new 400-image KITTI cohort is disjoint from all 28 released metric-validation
  drives and both earlier evaluation cohorts. 540 vehicles in 228 images from 27
  eligible drives supply 253947 laser references. The old audit finds 12 exact
  validation images and 198 images from validation-list drives.
- All revised evaluations were executed with physically five-channel deployed
  refiners. Both datasets use the same frozen predicted-mask source. Scene20's
  GT/predicted-mask conditions share 3287 observations and identical reference sets.
- Mean/sample-SD summaries, every seed and paired seed-t/cluster-bootstrap
  intervals are saved. The bootstrap uses 10000 paired draws and does not treat
  pixels as independent replicates.
- Both RGB-only inference branches were executed on the audited example 000107.
  They use the same target vehicle, contain no GT/angle/calibration input and
  preserve the background. Figure selection uses detector size/count, not errors.
- Weak and strong refiner forward/backward passes succeed on synthetic crops.
  Outputs have the expected shape, centered masks and finite nonzero head gradients.
- Rebuilding canonical geometry from released annotations matches all 616 cached
  crops with a fitted body frame: masks are identical and maximum coordinate
  difference is 0.0. The complete ROI manifest contains 639 crops; unfitted
  objects remain excluded by the published selection.
- All 1600 raw files for the revised cohort were downloaded/extracted with ZIP CRC
  checks. Retries recovered dropped large member responses.
- All pinned Python package versions are available on PyPI and support Python 3.10.
- Lightweight tests verify portable metadata, the 761-capture/400-frame selections,
  absence of inherited completion markers, selected ZIP extraction and the ten
  recorded table rows. GitHub Actions runs these checks without ML dependencies.
- A separate staged checkout without ML dependencies passes Python compilation,
  all five lightweight tests, audited table export, workspace initialization and
  the current recipe dry run. The historical table replay also remains available.
- The bilingual paper checker passes: 16 matching equations, 110 matching numeric
  table values (including SDs), matching citations and five corresponding figures.
  Both manuscripts compile without warnings and are visually reviewed.
- Explicit axis/floor formulas match the implemented operations with maximum
  numerical difference 0.0; recorded front-axis checks and all 16 angular bin counts
  are preserved in geometry_definition_audit.json.

The original prior/teacher/student training recipe was not rerun from raw data for
this revision. The twelve new controls and revised evaluations were run. Training
and data preparation reuse the original implementations with fixed annotations;
new results live in runs/revision_v15, leaving the archived result bytes intact.
The repository contains experiment records and source code; refiner weights are
created by training, while upstream pretrained weights are downloaded separately.


Review follow-up (2026-11-30): the DA angle-free auxiliary control now preserves
its explicit teacher selection. Three new 15-epoch runs use teacherB and no angle
head losses; protocols and KITTI records are under runs/review_v16. All other main
checkpoints and evaluation positions remain fixed. Camera-to-scan/source-image
round trips and original teacher validation logs are recorded in review_evidence.json.

A clean staged checkout passes compilation, five lightweight tests, current-table
export, workspace initialization and the complete current-recipe dry run. The
bilingual checker compares 16 numbered and 7 unnumbered display equations plus
110 table numeric cells against the current review_v16 record.
