# Instance Depth Refinement via Viewpoint-Privileged Distillation

Research code for **Instance Depth Refinement via Viewpoint-Privileged
Distillation: A Case Study on Vehicles**.

[English paper](paper_en.pdf) ·
[Chinese paper](manuscript/论文中文版.pdf) ·
[Full reproduction guide](docs/reproduction/REPRODUCE.md) ·
[中文复现说明](docs/reproduction/REPRODUCE_zh.md)

We refine visible vehicle depth within instance masks. Observation angles guide
teachers during training; deployed students use RGB, a depth prior and vehicle
masks. We study an ImageNet-initialized ResNet-18 depth baseline and the official
Depth Anything V2 outdoor metric Base prior, with optional 3DRealCar RGB-D transfer.

## Quick start: inspect the reported results

Only standard Python is required for this command:

    git clone https://github.com/kitakitaki/Viewpoint-Privileged-Distillation.git
    cd Viewpoint-Privileged-Distillation
    python reproduce.py tables --output artifacts/reported-tables

It exports the archived paper results to CSV. To train and evaluate new models,
follow the pipeline below.

| Method | ResNet-18 KITTI shape MAE/m | DA-V2 Base KITTI shape MAE/m |
|---|---:|---:|
| Prior only | 1.3850 | 1.2888 |
| Direct supervision | 0.3346 | 0.3988 |
| T₀ distillation | 0.3356 | 0.3972 |
| Tα distillation | 0.3313 | 0.4011 |
| Tα + 3DRealCar | 0.3256 | 0.3962 |

These are native-image, vehicle-equal means over the same 627 KITTI observations,
with three training runs for learned methods. Main results disable the shared
distance module. See [all table values and provenance](runs/paper_consolidation/paper_tables.json).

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
    python reproduce.py prepare-kitti --workspace workspaces/paper

Dataset links, archive names, storage and stage inputs/outputs are documented in
the [reproduction guide](docs/reproduction/REPRODUCE.md).
The 3DRealCar command uses the HQ200 archive downloaded through the authors' portal.
KITTI also accepts a local archive directory with --archives.

Run the fixed recipe:

    python reproduce.py run all --workspace workspaces/paper --dry-run
    python reproduce.py run all --workspace workspaces/paper
    python reproduce.py tables --workspace workspaces/paper --output artifacts/new-tables

The pipeline prepares both priors, trains paired teachers and matched students,
reprojects real RGB-D, evaluates at native pixels and generates the two main tables.
Seeds are 42, 7 and 123. The original full-image depth prior trains for 12 epochs;
teacher/student/adaptation stages use the recorded 15-epoch recipes.
For individual stages and resume behavior, see the full guide.

## Inference

After training the respective branches:

    python reproduce.py infer --workspace workspaces/paper --prior resnet18 --image /path/to/image.png --output artifacts/weak-demo
    python reproduce.py infer --workspace workspaces/paper --prior da --image /path/to/image.png --output artifacts/da-demo

Outputs include a comparison image, prior/final depth arrays, vehicle masks,
per-vehicle intermediate predictions and checkpoint hashes. Add --device cpu for
CPU inference. No angle predictor, renderer, GT depth or calibration is used.
Refiner weights are produced by the training stages and are not included as Git objects.

## Code and records

| Path | Purpose |
|---|---|
| reproduce.py / reproduction/ | Public CLI, independent workspaces, raw-data preparation and inference |
| scripts/ | Original models, losses, renderer and native-pixel evaluators |
| data/manifests/ | Fixed road frames, vehicle crops and splits |
| runs/ | Recorded metrics, derived geometry annotations, protocols and frozen sources |
| runs/paper_consolidation/ | Current paper's two native-pixel tables and per-vehicle weak-prior results |
| third_party/depth_anything_v2/ | Pinned official metric-depth implementation and upstream license |
| tests/ | Lightweight packaging and selection checks |
| manuscript/ | English and Chinese sources, figures and reading copies |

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

For local Chinese manuscript editing and editor setup, see
[the manuscript editing guide](docs/reproduction/LOCAL_WORKSPACE_zh.md).
