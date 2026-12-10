# Vehicle Instance Depth Refinement with Viewpoint-Privileged Distillation

Authors: Siyu Long, Zitao Du, and Sen Zhang (corresponding author).

[Full reproduction guide](docs/reproduction/REPRODUCE.md) ·
[中文复现说明](docs/reproduction/REPRODUCE_zh.md)

Manuscript sources and paper PDFs are maintained separately from this code repository.

We refine visible vehicle depth within instance masks. Observation angles guide
teachers during training; deployed students use RGB, a depth prior and vehicle
masks. We study an ImageNet-initialized ResNet-18 depth baseline and the official
Depth Anything V2 outdoor metric Base prior, with optional 3DRealCar RGB-D transfer.
Both prior routes directly predict centered vehicle depth shape with the same refiner and core training recipe.

Final inference weights for all three seeds are available in
[Release v1.0.0](https://github.com/kitakitaki/Viewpoint-Privileged-Distillation/releases/tag/v1.0.0).
The [model card](docs/releases/MODEL_CARD.md) describes their contents and checksums.

Download and extract the desired bundle into `weights/`, install the dependencies
below, then run without training or dataset preparation:

    python reproduce.py infer --prior resnet18 --weights weights/vpd-resnet18-v1.0.0 --image /path/to/image.png --output artifacts/resnet-demo
    python reproduce.py infer --prior da --weights weights/vpd-da-v1.0.0 --image /path/to/image.png --output artifacts/da-demo

Seed 42 is the default; `--seed 7` and `--seed 123` select the other released runs.
Mask R-CNN and the official DA Base prior download from their original sources
on first use. The ResNet-18 depth prior is included in its bundle.

## Quick start: inspect the reported results

Only standard Python is required for this command:

    git clone https://github.com/kitakitaki/Viewpoint-Privileged-Distillation.git
    cd Viewpoint-Privileged-Distillation
    python reproduce.py tables --revision --output artifacts/reported-tables

It exports the archived paper results to CSV. To train and evaluate new models,
follow the pipeline below.

| Method | ResNet-18 KITTI shape MAE/m | DA-V2 Base KITTI shape MAE/m |
|---|---:|---:|
| Prior only | 1.4161 | 1.3207 |
| Direct supervision | 0.3515 | 0.4031 |
| Angle-free teacher distillation | 0.3512 | 0.4091 |
| Angle teacher distillation | 0.3472 | 0.4008 |
| Angle + reprojected 3DRealCar | 0.3413 | 0.3936 |

These are native-image, vehicle-equal means over three refiner seeds
on the same **540 observations / 228 images** from a fixed 400-image evaluation set.
All released DA metric-validation drives are excluded. Both datasets use the
same frozen Mask R-CNN input source;
Scene20 additionally compares GT/predicted masks on paired observations.
Compared with direct supervision, angle distillation lowers mean shape error by 1.21% for ResNet-18
and 0.57% for DA. The paired seed intervals for these differences include zero. Both angle students improve over their angle-free distilled
controls in all three seeds. Reprojected real data and removal of angle labels
are compared separately in the complete study. Paper tables report vehicle-region AbsRel, RMSE, delta1 and Shape MAE for all
module ablations. Full-image evaluation compares each prior and its final
model on the same 400 frames. Absolute and mean-depth errors remain available
as diagnostics. Full-image AbsRel/RMSE increase slightly for both priors; shape
gains and overall depth accuracy are reported separately. See [the full report](runs/standard_metrics_v21/README_中文.md),
[metrics and paired intervals](runs/standard_metrics_v21/paper_tables.json),
[per-seed CSV](runs/standard_metrics_v21/per_seed_metrics.csv) and
[matched training details](docs/reproduction/DIRECT_SHAPE.md).

Relative to the matched angle-free teacher, the angle-conditioned teacher lowers
student shape MAE by 4.0 mm (ResNet-18) and 8.4 mm (DA). Excluding the five real
drives used to construct the virtual scenes leaves 520 observations and reductions
of 3.7 and 8.1 mm. The [subgroup analysis](runs/kitti_subgroups/README.md) includes
the paired intervals, vehicle distance bins and a command to reproduce them.

## Install

Reference environment: Python 3.10, PyTorch 2.5.1, torchvision 0.20.1, CUDA 12.1.

    conda env create -f environment.yml
    conda activate viewpoint-depth
    python reproduce.py doctor

Alternatively, create a Python 3.10 environment and install:

    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -r requirements.txt

Training requires an NVIDIA CUDA GPU. CPU inference is available.
LaTeX and the author's editor/AI tools are not training dependencies.

## From raw data to the paper tables

Create a separate workspace so new runs do not overwrite the archived experiments:

    python reproduce.py init --workspace workspaces/paper

Obtain the official datasets and prepare their fixed selections:

    python reproduce.py prepare-vkitti --workspace workspaces/paper --archives /path/to/vkitti-archives
    python reproduce.py prepare-realcar --workspace workspaces/paper --hq200 /path/to/HQ200.zip

Dataset links, archive names, storage and stage inputs/outputs are documented in
the [reproduction guide](docs/reproduction/REPRODUCE.md).
The 3DRealCar command uses the HQ200 archive downloaded through the authors' portal.
The direct-prepare stage fetches the fixed KITTI cohort automatically. To reuse local
object archives, prepare it first with:

    python reproduce.py prepare-kitti --workspace workspaces/paper --revision --archives /path/to/kitti-archives

Run the fixed recipe:

    python reproduce.py run current --workspace workspaces/paper --dry-run
    python reproduce.py run current --workspace workspaces/paper
    python reproduce.py tables --revision --workspace workspaces/paper --output artifacts/new-tables

The pipeline prepares both priors, trains paired teachers and matched students,
reprojects real RGB-D, runs the new auxiliary controls and mask-source comparisons,
evaluates the audited cohort and generates all five paper tables.
A 101-point Scene18 validation grid selects the real-student fusion weights:
0.37 for ResNet-18 and 0.44 for DA, shared by all auxiliary controls within each
prior. No retraining is needed for the weight scan.
Seeds are 42, 7 and 123. The original full-image depth prior trains for 12 epochs;
teacher/student/adaptation stages use the recorded 15-epoch recipes.
The final `standard-metrics` stage adds local depth metrics and full-image
prior/final evaluation with fixed weights. See [metric scopes](docs/reproduction/STANDARD_METRICS.md).
For individual stages and resume behavior, see the full guide.
Use run current for the paper recipe. Individual historical stages and table
replay without --revision remain available for provenance.

## Inference

After training the respective branches:

    python reproduce.py infer --workspace workspaces/paper --prior resnet18 --image /path/to/image.png --output artifacts/weak-demo
    python reproduce.py infer --workspace workspaces/paper --prior da --image /path/to/image.png --output artifacts/da-demo

Outputs include a comparison image, prior/final depth arrays, vehicle masks,
per-vehicle intermediate predictions and checkpoint hashes. Add --device cpu for
CPU inference. No angle predictor, renderer, GT depth or calibration is used.
Refiner weights can be downloaded from Releases or produced by the training
stages; binary weights are not stored as Git objects.

## Code and records

| Path | Purpose |
|---|---|
| reproduce.py / reproduction/ | Public CLI, independent workspaces, raw-data preparation and inference |
| revision/ | Split audits, matched mask evaluation, auxiliary controls and paired uncertainty |
| scripts/ | Original models, losses, renderer and native-pixel evaluators |
| data/manifests/ | Fixed road frames, vehicle crops and splits |
| runs/ | Recorded metrics, derived geometry annotations, protocols and frozen sources |
| runs/paper_consolidation/ | Archived pre-audit tables and original per-vehicle weak-prior results |
| runs/revision_v15/ | Revised main tables, 540-car cohort, mask controls and per-seed records |
| runs/standard_metrics_v21/ | Current four-metric vehicle ablations, final-only full-image evaluation and per-seed scores |
| runs/selected_fusion_v20/ | Validation-selected fusion records and paired comparisons |
| runs/fusion_grid_v19/ | 101-point validation grid and selected coefficients |
| runs/direct_v18/ | Direct-shape training, teacher evidence, protocols and model index |
| runs/residual_v17/ | Archived residual study with original results and frozen sources |
| third_party/depth_anything_v2/ | Pinned official metric-depth implementation and upstream license |
| tests/ | Lightweight packaging and selection checks |
| runs/kitti_subgroups/ | Paired comparisons after excluding five source drives, and results by vehicle distance |

Historical scripts remain for provenance; their version numbers are experiment
stages, not a requirement to rerun every exploratory method. The public entry
point invokes the final scientific recipe. It converts Windows-relative paths in
workspace metadata copies and does not inherit old completion flags or caches.

## Checks

    python -m unittest discover -s tests -v
    python reproduction/smoke.py --workspace workspaces/paper

The first command uses standard Python. The second checks forward/backward model
contracts with synthetic inputs after installing the training dependencies.
It requires no datasets or pretrained weights.
See [the validation record](docs/reproduction/VALIDATION.md) for checks performed
on this release.

## Data and model sources

- [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)
- [3DRealCar](https://xiaobiaodu.github.io/3drealcar/download.html)
- [KITTI object benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
- [Depth Anything V2 metric models](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

Upstream data and models retain their respective licenses. DA source is pinned
and official checkpoint SHA256 values are verified. The official DA metric
training list includes Scene18 and Scene20, so virtual scores are in-domain
diagnostics; KITTI is the real-road comparison.

## License

Original code: [MIT](LICENSE). Released trained weights: [CC BY-NC-SA 3.0](docs/releases/WEIGHTS_LICENSE.txt).
Third-party components and dataset-derived material retain their upstream terms;
see [license scope and notices](NOTICE.md).
