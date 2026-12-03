# Reproduction and audited-experiment validation

## Final inference-weight release: 2026-12-03

- Exported the paper's six S_D/S_R pairs (two priors, three seeds) plus the
  trained ResNet-18 prior. All 13 files contain model tensors only and load with
  `weights_only=True`. Five-channel deployment and seven-channel angle-free
  training outputs agree exactly on the export check (maximum difference 0.0).
- The extracted ZIP bundles run through `reproduce.py infer --weights` in a clean
  inference tree without training runs or datasets. On RGB frame 000107, both
  routes exactly match the existing pipeline's prior/final arrays and masks
  (maximum pixel difference 0.0), with eta=0.37/0.44 and unchanged background.
- Eight standard-library packaging/release tests pass, including bundle selection,
  wrong-prior rejection and damaged-download detection. All source and export
  checksums are in `docs/releases/v1.0.0.json` and each bundle's manifest.
- Binary checkpoints are distributed through GitHub Releases, not Git history.
  The original code uses MIT; trained parameters have a separate noncommercial
  license. Third-party components retain their licenses. Reference downloads and
  obsolete writing templates are excluded from the current source tree; local
  copies remain available.


## Vehicle and full-image metrics: 2026-12-03

- Rescored all eight refiners/controls and the fixed prior for both routes on
  the identical 540 KITTI observations. AbsRel, SqRel, RMSE, RMSElog and delta1/2/3
  accompany the three existing MAEs. All 50 per-vehicle metric files match the
  archived identities, reference counts and old MAE values exactly (max error 0.0).
- Evaluated prior/final depth on all 400 fixed frames using all unique visible
  laser projections at 0.1 < z <= 80 m, with equal image weighting. Each final
  branch has three seeds; priors have one frozen checkpoint. Background values
  remain unchanged and all detector-qualified cars participate in composition.
- The new full-image composition matches the public deployment example 000107
  exactly for both priors: maximum pixel difference 0.0, identical assigned masks.
- Three metric tests agree with the official pinned DA V2 definitions, check
  strict delta thresholds, and distinguish shape flattening from distance shifts.
  Five packaging tests also verify local/global scope separation and unit labels.
- Verified 160 linked raw score files, seven frozen evaluation-source snapshots
  and 48 checkpoint hashes. All earlier raw experiment records remain unchanged.
- Main and auxiliary vehicle tables use AbsRel/RMSE/delta1/Shape MAE; one separate
  table compares only each prior and its final full-image output. The bilingual
  checker verifies 218 numeric table cells, sixteen numbered equations, seven
  unnumbered displays, five tables, six figures and eleven references.
- Current records and per-seed exports are in `runs/standard_metrics_v21`.
  Scope definitions and final-stage commands are in `STANDARD_METRICS.md`.

## Current validation-selected fusion: 2026-12-03

- Fixed trained students were combined over 101 coefficients (0 to 1, step 0.01).
  Scene18's 995 vehicle crops, averaged equally over vehicles and three seeds,
  select auxiliary weights 0.37 for ResNet-18 and 0.44 for DA. KITTI does not
  select the weight. All auxiliary controls share the selected value per prior.
- Completed native KITTI auxiliary controls and both paired Scene20 mask
  evaluations. The current record contains 102 verified metric-file hashes,
  48 unchanged checkpoint hashes and four frozen evaluation-source snapshots.
  Original direct-shape/grid records remain byte-identical.
- Recomputed three-seed means, sample SDs, paired seed and sequence intervals,
  and all four tables. Current results are under `runs/selected_fusion_v20`;
  the scan remains under `runs/fusion_grid_v19`.
- Both RGB-only example branches were regenerated. The public inference CLI's
  defaults read 0.37/0.44 from the current record and reproduce the explicitly
  weighted example depths with maximum pixel difference 0.0. Backgrounds are
  unchanged and no angle/ground-truth input is read.
- Chinese plot assets are exact copies of the supplied MATLAB PNGs. English
  panels use the same saved 101-point CSV without SD bands or legends. Figure
  provenance and minima are recorded in `fusion_weight_sources.json`.
- Bilingual checks match sixteen numbered equations, seven unnumbered displays,
  110 numerical table cells, six figures and eleven references. Both papers
  compile without warnings and are rendered for visual review.
- Five lightweight tests, table replay, independent workspace initialization and
  the complete current-recipe dry run pass without machine-learning packages.

## Direct-shape training study: 2026-12-02

- Completed thirty DA refiner runs: paired teachers, directly supervised and two
  distilled students, plus five auxiliary settings, each with three seeds and
  fifteen epochs. The weak-prior route reuses its original direct-shape models.
  Both routes use the same original core recipe and centered-shape output.
- Adoption was determined on Scene18 before new KITTI scores were opened. The
  nine DA student validation scores all decreased; their macro mean changed
  from 0.190248 to 0.160017 m. Core learning rate is constant; auxiliary branches
  retain their recorded cosine schedule and arithmetic settings.
- Native KITTI evaluation and both paired Scene20 mask conditions are complete.
  All 102 raw metric-file hashes survive export from the Git index. Fifteen
  frozen training-source snapshots, four fixed annotations, the twenty-four
  reused weak checkpoints and thirty new DA checkpoints were checked locally.
- The clean staged checkout passes all five packaging tests, current-table
  replay, independent workspace initialization and the full current-recipe dry
  run in a standard-library-only environment. No model weights are Git objects.
- Synthetic forward/backward checks pass in that clean workspace. Five-channel
  deployment matches angle-free seven-channel inference after a nonzero output
  update; historical residual inference remains compatible.
- Refreshed DA inference on KITTI frame 000107 preserves the background exactly.
  The matching weak illustration reuses verified source weights. Both examples
  use the same frame, instance and masks, with fixed before/after color scales.
- Bilingual checks match sixteen numbered equations, seven unnumbered displays,
  110 numeric table cells, five figures and eleven references. Both eight-page
  PDFs compile without warnings, match their current source hashes and were
  rendered for visual inspection. Chinese Fig. 4 is at the lower left of page 7,
  with Fig. 5 at the upper right.
- Results, paired uncertainty, per-seed CSV, teacher evidence, checkpoint hashes,
  source snapshots and the Chinese report are under `runs/direct_v18`.
  Training and inference instructions are in `DIRECT_SHAPE.md`.

## Archived matched residual study: 2026-12-02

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
