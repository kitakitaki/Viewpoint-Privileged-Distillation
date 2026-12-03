# Final inference weights — v1.0.0

Models accompany *Instance Depth Refinement via Viewpoint-Privileged
Distillation: A Case Study on Vehicles*. This is a research release of the
reported models, not a claim of conference acceptance.

## Bundles

| Asset | Contents | Real-student weight |
|---|---|---:|
| vpd-resnet18-v1.0.0.zip | Trained ResNet-18 depth prior, S_D and S_R for seeds 42/7/123 | 0.37 |
| vpd-da-v1.0.0.zip | S_D and S_R for seeds 42/7/123, used with official DA V2 Metric Base | 0.44 |

Each student uses five channels: RGB, prior depth divided by 80, and the
vehicle mask. No observation angles or training heads are required. Outputs
are centered vehicle depth shapes, fused as `(1-eta)*S_D + eta*S_R` and composed
inside predicted masks. Shared-distance correction is disabled. Seed 42 is the
paper's demonstration model; the three seeds are individual runs, not an ensemble.

The original training files are unchanged. Exports contain only model tensors;
angle input channels are removed. Each manifest records the original and export
SHA256, tensor-export validation, seeds, fusion coefficient and paper-data hash.

## Run

Use the repository at tag `v1.0.0`, install its training/inference dependencies,
download the desired ZIP from Releases and extract it into `weights/`:

```text
python reproduce.py infer --prior resnet18 --weights weights/vpd-resnet18-v1.0.0 --image /path/to/image.png --output artifacts/resnet-demo
python reproduce.py infer --prior da --weights weights/vpd-da-v1.0.0 --image /path/to/image.png --output artifacts/da-demo
```

Add `--seed 7` or `--seed 123` to select another run, and `--device cpu` for CPU
inference. No training workspace or dataset is needed for these commands.
Checksums are verified before loading. Mask R-CNN weights download through
torchvision on first use. The DA route also downloads and verifies the official
outdoor metric Base checkpoint on first use (approximately 390 MB).

Outputs include `comparison.png`, metric depth arrays, predicted masks,
per-vehicle intermediate arrays and checkpoint hashes.

## Evaluation scope

The frozen KITTI cohort contains 540 eligible vehicle observations in 228 of
400 frames. Vehicle-equal shape MAE (three-run mean/sample SD) is
0.3413 ± 0.0032 m for ResNet-18 and 0.3936 ± 0.0064 m for DA with real-data
adaptation. The task is local shape refinement; full-image AbsRel/RMSE rise
slightly versus the priors. Published scores and fixed splits remain under
`runs/standard_metrics_v21/` and `data/manifests/`.

## Licenses and sources

Original source code: MIT. Released model parameters: CC BY-NC-SA 3.0, as stated
in `WEIGHTS_LICENSE.txt`. Third-party code, datasets and pretrained models keep
their upstream terms. These bundles contain no raw dataset images, DA pretrained
weights or Mask R-CNN pretrained weights.

- Virtual KITTI 2: https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/
- 3DRealCar: https://xiaobiaodu.github.io/3drealcar/download.html
- KITTI: https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
- DA V2: https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth

Repository: https://github.com/kitakitaki/Viewpoint-Privileged-Distillation
