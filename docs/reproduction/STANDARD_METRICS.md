# Vehicle ablations and full-image depth metrics

The paper's vehicle tables report AbsRel, RMSE (m), delta1 (a fraction) and
centered Shape MAE (m). Saved records additionally include SqRel, RMSElog,
delta2/delta3, absolute MAE and mean-depth MAE. Means and sample SDs cover
refiner seeds 42, 7 and 123; frozen priors have one checkpoint.
Paper tables retain five decimals for AbsRel/delta1 and four for RMSE/Shape MAE,
so small nonzero seed SDs remain visible. CSV/JSON records retain full precision.

## Evaluation scopes

- Vehicle ablations retain the exact 540 observations and 253947 sparse
  reference pixels selected in `runs/revision_v15`. Each vehicle has equal
  weight. All core and auxiliary methods are scored. The predicted masks,
  crop interpolation, centering and output clipping follow the saved study.
- Full-image evaluation uses the same fixed 400 KITTI images. All laser points
  projecting into the image at camera depth 0.1 < z <= 80 m are considered;
  nearest-depth deduplication retains one point per native pixel. No object-box
  or ground exclusion is applied. Images have equal weight. Each prior is
  compared with its final fused model; intermediate-module whole-image
  ablations are deliberately omitted from the paper.
- Deployment uses every predicted car with score >=0.5 and mask area >=1000,
  including predictions without an eligible evaluation label. Overlaps follow
  detection score order and corrections are recentered on the assigned masks.
  Background values stay unchanged. Labels and calibration construct evaluation
  references; they are not network inputs.

Metric predictions are directly evaluated in metres, with clipping to 0.1--80 m
and no ground-truth scale alignment. delta_k uses the strict threshold
`max(pred/gt, gt/pred) < 1.25**k`. Definitions match the pinned official DA V2
metric code; `python -m unittest revision.test_depth_metrics -v` checks numerical
agreement and separates flattened-shape errors from constant-distance shifts.

## Reproduce

After the fixed direct-shape models and validation-selected fusion stage:

    python reproduce.py run standard-metrics --workspace workspaces/paper
    python reproduce.py tables --revision --workspace workspaces/paper --output artifacts/tables

The complete `run current` recipe includes this stage. No model is retrained
for the metric extension. The selected real-student weights remain 0.37 for
ResNet-18 and 0.44 for DA, chosen on Scene18 before KITTI evaluation.

For existing inputs in the author's checkout, write results separately:

    python -m revision.standard_evaluation --run-root workspaces/standard_metrics_v21/runs/standard_metrics_v21 --publish runs/standard_metrics_v21
    python -m revision.tables

`--stage vehicle`, `--stage full`, and `--stage report` resume individual stages.
Large frame caches remain in the workspace. Released JSON records retain every
per-vehicle/per-image score, checkpoint and source hashes, and references to the
unchanged prior study. The report verifies numerical agreement of the three
legacy MAEs before publishing.

## Records

- `runs/standard_metrics_v21/paper_tables.json`: all methods, scopes and seeds.
- `vehicle_metrics.csv`: vehicle-equal means/SDs, with explicit units.
- `full_image_metrics.csv`: image-equal prior/final results.
- `per_seed_metrics.csv`: all saved metrics for each refiner seed.
- `protocol.json`, `source/`, `full_image_inputs.json`: fixed conditions,
  frozen evaluation sources and input hashes.

Scene20's paired mask-source table remains the dense Shape-MAE diagnostic from
the fixed study. Its original raw files and all earlier experiment bytes are
preserved.
