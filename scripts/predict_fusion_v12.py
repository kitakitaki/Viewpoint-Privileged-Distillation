"""RGB-only v12 inference through the already checked full-image pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

import predict_fusion_v8 as prediction
from fusion_student_v8 import FusedStudent
from fusion_student_v12 import ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "frozen_fusion/real_seed42/depth_only.pt",
    )
    parser.add_argument(
        "--image",
        default="data/vkitti2_selected/Scene18/clone/frames/rgb/Camera_0/rgb_00097.jpg",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "rgb_only_demo")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = FusedStudent(None, saved["source"], saved["coefficient"])
    model.load_state_dict(saved["model"])
    prediction.ROOT = ROOT
    prediction.FusedStudent = lambda seed, source: model
    sys.argv = [
        sys.argv[0],
        "--image",
        args.image,
        "--output",
        str(args.output),
        "--device",
        args.device,
    ]
    prediction.main()
    path = args.output / "inference.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata.update(
        shape_checkpoint=str(args.checkpoint),
        shape_checkpoint_sha256=hashlib.sha256(
            args.checkpoint.read_bytes()
        ).hexdigest(),
        selection="Frozen v12; Scene18-selected checkpoint; fixed validation-frame visualization",
        shape_training_checkpoints_loaded=False,
    )
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
