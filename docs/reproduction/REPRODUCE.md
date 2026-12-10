# Reproduce the paper

The current manuscript uses the same direct-shape refiner on both frozen priors.
Follow [AUDITED_REVISION.md](AUDITED_REVISION.md) for the fixed evaluation protocol
and [DIRECT_SHAPE.md](DIRECT_SHAPE.md) for training after the shared
environment and raw Virtual KITTI/3DRealCar preparation below.
Use run current and tables --revision.

For inference without training, download the three-seed final bundles from
[Release v1.0.0](https://github.com/kitakitaki/Viewpoint-Privileged-Distillation/releases/tag/v1.0.0)
and follow the [model card](../releases/MODEL_CARD.md). The `--weights` inference
option loads the extracted bundle directly, with checksum verification; it does
not require any datasets or an initialized training workspace.

Run commands from the repository root. Use Python 3.10 and the pinned environment
in environment.yml or requirements.txt. Training uses CUDA. The reference
environment was PyTorch 2.5.1, CUDA 12.1 and an NVIDIA RTX 4060 Laptop GPU.

## 1. Create an independent workspace

    python reproduce.py doctor
    python reproduce.py init --workspace workspaces/paper
    python reproduce.py list

The workspace receives source copies and fixed data-selection annotations.
It does not inherit historical completion markers, weights or old result caches.
This prevents a clean checkout from skipping training because a saved
complete.json exists without its excluded best.pt.

The metadata copies convert project-relative Windows paths to portable paths.
Original result JSON and frozen source snapshots retain their original bytes.
Use a new workspace after updating the repository: existing workspaces retain
their creation-time source copies.

## 2. Obtain raw data

### Virtual KITTI 2

Use the [official download page](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/).
The required version-2.0.3 archives contain RGB, depth, instance segmentation
and text ground truth. Reuse existing archives or download missing ones:

    python reproduce.py prepare-vkitti --workspace workspaces/paper --archives /path/to/vkitti-archives

The command verifies RGB/depth MD5 values and extracts the exact frames in
data/manifests/frames.csv. Large downloads resume from .part files.
Keep the small text-ground-truth archive: geometry preparation reads calibration
and object poses from it.

Training scenes are Scene01/02/06, validation is Scene18, and dense testing uses
Scene20 clone Camera_0. Crop counts are 3382/995/3942. The split is fixed.

### 3DRealCar HQ200

Download HQ200.zip through the authors'
[download page](https://xiaobiaodu.github.io/3drealcar/download.html).
Extract only the fixed paper selection:

    python reproduce.py prepare-realcar --workspace workspaces/paper --hq200 /path/to/HQ200.zip

This extracts 761 complete captures of 28 cars: RGB, optical-axis scanner depth,
confidence maps and camera metadata. ROI preprocessing retains 639 crops.
The released geometry annotations select 18 training cars/466 views,
3 validation cars/83 views and 2 test cars/60 views.
Front-axis signs were visually checked; they are derived annotations, not
author-provided observation-angle ground truth.

Coordinate arrays are rebuilt from those fixed annotations. The old 136 MB ZIP
member listing, temporary Google Drive URLs and the author's private caches are
not required.

### KITTI object benchmark

Either supply the four official object benchmark archives:

    python reproduce.py prepare-kitti --workspace workspaces/paper --revision --archives /path/to/kitti-archives

or fetch only the selected ZIP members from the public official S3 mirror:

    python reproduce.py prepare-kitti --workspace workspaces/paper --revision

The filenames are data_object_image_2.zip, data_object_velodyne.zip,
data_object_calib.zip and data_object_label_2.zip. ZIP members are CRC checked.
The committed protocol fixes all 400 frame IDs, excludes DA's released validation
drives and retains 540 vehicle observations in 228 images and 253947 laser points.
These frames do not train the refiners.

Allow roughly 50 GB of workspace storage, plus any full raw archives retained.
Archive directories can be outside the checkout.

## 3. Run the training recipe

    python reproduce.py run current --workspace workspaces/paper --dry-run
    python reproduce.py run current --workspace workspaces/paper

Each command uses the workspace as cwd and the current Python interpreter.
Models and losses are reused from the original implementations:

| Stage | Inputs → outputs |
|---|---|
| weak-prior | Road RGB/depth → ResNet-18 depth prior and ROI arrays |
| weak-teachers | Road ROIs/GT angles → paired angle-free/angle teachers, seeds 42/7/123 |
| weak-students | Common initialization → direct/angle-free/angle students |
| real-cache | Selected RGB-D → scan ROIs and fixed body-frame arrays |
| real-reproject-weak | Scan RGB-D and train road placements → aligned auxiliary ROIs |
| weak-real | Road and auxiliary ROIs → main real-adapted branch and road controls |
| da-setup | Pinned official source/checkpoints → DA metric Base/Small |
| da-cache | Same road ROIs → native DA priors and DA-input ROIs |
| real-reproject-da | Same RGB-D placements → auxiliary ROIs with DA prior |
| direct-prepare | Fixed KITTI data, masks, priors and raw-scan inputs → evaluation cache and weak auxiliary controls |
| direct | DA road/auxiliary ROIs → matched teachers/students and model index |
| selected-fusion | Fixed student outputs → validation grid, selected weights and matched native scores |
| standard-metrics | Same fixed models → four-metric vehicle ablations, final-only 400-frame full-image comparison and five paper tables |

The original full-image depth prior trains for 12 epochs. Teacher, student and
adaptation branches use the recorded 15-epoch recipes and seeds 42, 7 and 123.
Teacher B/D in historical filenames mean the angle-free/angle teacher. Final students do not receive
angles at inference. Fusion uses `(1-eta) * main_shape + eta * real_shape`. A Scene18 validation
grid (0 to 1, step 0.01) selects eta=0.37 for ResNet-18 and eta=0.44 for DA;
each prior uses the same value for all auxiliary controls.

Continue from a selected unfinished stage:

    python reproduce.py run direct-prepare direct selected-fusion standard-metrics --workspace workspaces/paper

Repeating a weak training stage starts that training again. Direct-shape DA branches skip
completion markers produced in this new workspace. Use a new workspace for a
separate full run rather than overwriting archived results.

The implementation also computes matching auxiliary controls. Main tables set a=0,
reporting four student settings plus the prior.

DA source is pinned to a561b849ebae10a6f5ef49e26c83cbbcd36c71bf and official
checkpoint SHA256 values are checked. The pinned torchvision obtains ResNet-18
ImageNet and COCO Mask R-CNN weights.

## 4. Read new or archived tables

After evaluating new models:

    python reproduce.py tables --revision --workspace workspaces/paper --output artifacts/new-tables

Detailed results are in the workspace's runs/standard_metrics_v21 directory.
All three metrics average reference pixels within each vehicle, then weight vehicles
equally. Absolute MAE compares depths; shape MAE centers prediction and reference
separately over their evaluation positions. Tables average three training runs,
not three model predictions.

To inspect the already reported results without datasets or PyTorch:

    python reproduce.py tables --revision --output artifacts/reported-tables

Both evaluations use fixed predicted masks; Scene20 additionally compares GT and
predicted masks at paired reference positions. KITTI uses laser references.
The official DA metric training list includes Scene18/Scene20:
virtual results are in-domain diagnostics and KITTI supplies the real-road comparison.

## 5. RGB-only inference

After the corresponding training stages:

    python reproduce.py infer --workspace workspaces/paper --prior resnet18 --image /path/to/image.png --output artifacts/weak-demo
    python reproduce.py infer --workspace workspaces/paper --prior da --image /path/to/image.png --output artifacts/da-demo

Outputs include comparison.png, native prior/final arrays, the vehicle mask,
per-vehicle intermediate outputs and checkpoint SHA256 metadata.
Residuals are recentered in the native instance mask and only vehicle pixels
change. Inference reads no GT depth, angle or calibration and runs no renderer.
Use --device cpu for CPU inference; training needs CUDA.

Refiner weights are downloadable from Releases or produced by training; binary
weights are not distributed as Git objects.
The old predict_fusion_v12.py is retained for historical runs. The unified command
uses the current paper's mean-preserving composition for both priors.
The inference CLI selects a completed direct-shape study automatically. It loads
the original weak-prior students and the new matched DA students; both predict
centered shape, then subtract the crop prior shape to form the pasted correction.

## 6. Checks and source layout

Packaging/selection tests require standard Python only:

    python -m unittest discover -s tests -v

With training dependencies installed, synthetic forward/backward checks need
neither raw datasets nor pretrained weights:

    python reproduction/smoke.py --workspace workspaces/paper

Preparation checks selected identities against fixed manifests. Table collection
checks paired vehicle order. Newly trained weights can vary with hardware/backend.

The reproduction directory contains orchestration. Models, losses, rendering and
metrics remain in scripts, connected to the saved source snapshots.
scripts/archive contains earlier research implementations and is not invoked by
this pipeline. Author-specific editor settings, launchers and paper-rewriting
tools are excluded from Git. Original metrics and protocols remain under runs.

Manuscript sources, paper PDFs and author-only writing tools are maintained
locally and are not distributed with this code repository.

Current metric scopes and final-stage commands: [STANDARD_METRICS.md](STANDARD_METRICS.md).

For the additional source-drive exclusion and distance-bin comparisons, see the [KITTI subgroup analysis](../../runs/kitti_subgroups/README.md).
