# Audited manuscript protocol

Current manuscript records are in `runs/residual_v17`, with the matched residual
training described in [MATCHED_RESIDUAL.md](MATCHED_RESIDUAL.md). The fixed
datasets, masks, seeds and evaluation positions below are retained. The DA
angle-free auxiliary control uses `teacher_mode="B"` and its recorded v16 weights.
Earlier metrics and source snapshots remain in their original directories.
Read the current recorded tables:

    python reproduce.py tables --revision --output artifacts/audited-tables

## Training from raw data

Use the environment, Virtual KITTI archive extraction and HQ200 extraction in
[REPRODUCE.md](REPRODUCE.md). Create a new independent workspace, then:

    python reproduce.py run current --workspace workspaces/paper --dry-run
    python reproduce.py run current --workspace workspaces/paper
    python reproduce.py tables --revision --workspace workspaces/paper --output artifacts/new-tables

The current recipe trains both original priors/teachers/students, prepares real
geometry and joint reprojections, and invokes revision/run.py. It skips the
superseded original KITTI evaluations. The revision stage downloads its new
400-image cohort, prepares predicted masks, trains twelve new auxiliary-control
models (two priors, raw scans/angle-label removal, three seeds), scores all arms,
computes uncertainty and exports the evaluation records. The subsequent residual
stage trains thirty weak-prior models with the common residual recipe, then
exports final metrics, teacher evidence, per-seed CSV and matched illustrations.

To reuse local KITTI object archives rather than download selected members:

    python reproduce.py prepare-kitti --workspace workspaces/paper --revision --archives /path/to/archives

Archive names are data_object_image_2.zip, data_object_velodyne.zip,
data_object_calib.zip and data_object_label_2.zip. Small archives are extracted
locally; large public archives use checked byte ranges and ZIP CRC. Interrupted
member responses retry and completed files are reused.

To repeat only the revision after all original training stages:

    python reproduce.py run revision --workspace workspaces/paper

The cohort/mask revision used the fixed original checkpoints and twelve control
runs. The matched residual study trains thirty weak-prior models while retaining
the frozen whole-image priors and the existing DA residual weights. Packaging
tests also run in a clean staged checkout without dataset or model files.

## Split audit

The official DA source is pinned to a561b849ebae10a6f5ef49e26c83cbbcd36c71bf.
Its metric training list includes 772/837 selected Scene20 frames and 314/339
Scene18 frames. Scene20 is held out from the locally trained ResNet-18 road prior
and refiners, but is a seen-scene diagnostic for the official DA metric prior.

The official KITTI devkit mapping converts object IDs to raw drive/frame IDs.
The old 400-image evaluation contains 12 exact released-validation images and
198 images from its 28 drives. The new cohort excludes every one of those drives,
the earlier 400 images and the earlier 80-image diagnostic cohort. Seed 20261129
selects400 new object IDs before downloading images or reading metrics.

The new 400 images span74 drives. The original car/reference filters retain540
vehicles in228 images from27 drives and253947 laser points. The cohort, object
mapping and intersection audit are committed under runs/revision_v15.
This audit concerns the released metric-stage train/validation lists.

## Masks and reference positions

Both datasets supply RGB, prior depth and the same frozen COCO Mask R-CNN input
source: car score0.5, native mask area1000, binary threshold 0.5. No GT angle,
reference depth or calibration enters an evaluated refiner.

Scene20 matches GT identities one-to-one with mask IoU>=0.5, retaining 3287 of
the 3942 originally eligible observations (mean matched IoU 0.9032). Its evaluation
positions are valid visible GT depths in the GT/predicted-mask intersection.
The paired GT-input condition uses the same vehicles and positions, replacing
the input mask and deriving its box from the visible GT silhouette. Both box
sources use identical1.25-times square expansion. This measures the combined
mask-and-box source change while holding the reference cohort fixed.

KITTI retains the original box IoU>=0.5 match, GT Car/truncation/occlusion/height
filters, projected nearest-depth z-buffer, labeled 3D membership, ground exclusion
and minimum 30-point rule. Its predicted masks are frozen once for all methods.

## Models, controls and statistics

Historical B/D checkpoint names mean the angle-free control teacher and the
angle-conditioned teacher. Paper notation is T_empty/T_alpha. The two zero maps
are a missing-angle sentinel; an actual zero angle would encode as(1,0).

Auxiliary arms keep primary 16+auxiliary 8 batch sizes,15 epochs, shared
initialization, data ordering and fusion 0.25. Raw-scan controls replace only the
auxiliary representation with the same 466 source views and length-normalized
scanner targets. Angle-label removal uses the angle-free teacher, disables both
angle-head losses, retains the reprojected relative-depth target and fuses with
the angle-free student. Existing matched extra-road/no-auxiliary controls are
also evaluated. Checkpoints are selected on Scene18, without tuning on new KITTI.

All three metrics use identical reference positions per instance, then equal
instance weights: absolute MAE, centered shape MAE and absolute error between
reference-position depth means. Tables report mean and sample SD across seeds
42/7/123. Each backbone prior is one frozen checkpoint, not three retrainings.

Paired differences are second minus first. The recorded intervals include a
paired seed t interval (df2) and10000 paired seed-and-cluster bootstrap draws.
KITTI clusters raw drives (27 with eligible cars); Scene20 uses 20-frame blocks.
Full-mask mean shifts before/after clipping are reported separately from the
mean-depth error at sparse reference positions.

## Outputs

- paper_tables.json: all metrics, per-seed means, mask-mean audits and intervals.
- per_seed_metrics.csv: every seed/condition/method; no seed is omitted.
- paper_tables.csv: every mean and sample SD across all three metrics.
- evaluation/: per-vehicle results and checkpoint hashes.
- kitti/protocol.json: sealed400 IDs and selection; kitti_mapping_audit.json: raw mapping.
- scene20/cohort.json: matching and coverage; geometry_definition_audit.json: axes/floor checks.
- manuscript/tables and manuscript/chinese/tables: generated table sources.

The example is the first numerical frame with at least two eligible cars and a
predicted mask>=10000 pixels (000107), selected without depth errors. Both priors
use the same vehicle. Predictions are RGB-only with unchanged backgrounds;
inference metadata records checkpoint hashes. Figure code is revision/qualitative.py.
