# Reproduction packaging validation

Validated on 2026-11-29 with Python 3.10, PyTorch 2.5.1, torchvision 0.20.1,
CUDA 12.1 and an NVIDIA RTX 4060 Laptop GPU.

- Both unified RGB inference branches were run on KITTI frame 000321. Their
  native prior/final arrays match the current paper examples exactly
  (maximum absolute difference 0.0 m); each detects two accepted vehicles.
- Weak and strong refiner forward/backward passes succeed on synthetic crops.
  Outputs have the expected shape, centered masks and finite nonzero head gradients.
- Rebuilding canonical geometry from released annotations matches all 616 cached
  crops with a fitted body frame: masks are identical and maximum coordinate
  difference is 0.0. The complete ROI manifest contains 639 crops; unfitted
  objects remain excluded by the published selection.
- Downloading a selected KITTI calibration member from the official remote ZIP
  succeeds with byte ranges and CRC verification.
- All pinned Python package versions are available on PyPI and support Python 3.10.
- Lightweight tests verify portable metadata, the 761-capture/400-frame selections,
  absence of inherited completion markers, selected ZIP extraction and the ten
  recorded table rows. GitHub Actions runs these checks without ML dependencies.
- An export of the staged Git tree passes compilation, all four tests, archived
  table export, independent workspace initialization and the full pipeline dry
  run in a fresh standard-library-only Python environment.
- The bilingual paper checker passes: 14 matching equations, 40 matching numeric
  table cells, matching citations and four corresponding figures.

The packaging check does not repeat full multi-seed training. Training and data
preparation use the original implementations and fixed annotations; newly trained
results are written to independent workspaces and evaluated by the same metric code.
The repository contains experiment records and source code; refiner weights are
created by training, while upstream pretrained weights are downloaded separately.
