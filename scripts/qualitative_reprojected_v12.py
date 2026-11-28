"""Fixed-frame qualitative comparisons, chosen before holdout model scoring."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from angle_distill_v5 import GeometryData
from evaluate_angle_distill_v5 import RightCameraData
from fusion_student_v12 import ROOT, load_student
from train_two_dataset_v3 import centre, per_mean

FRAMES = (0, 209, 418, 627)


def selection():
    records = {}
    for split, data in (
        ("test", GeometryData("test")),
        ("view30right", RightCameraData("data/vkitti2_view30right_holdout")),
        ("overcast", RightCameraData("data/vkitti2_overcast_holdout")),
    ):
        chosen = []
        for frame in FRAMES:
            candidates = [
                i for i, r in enumerate(data.rows) if int(r["frame"]) == frame
            ]
            i = max(candidates, key=lambda j: int(data[j][2].sum()))
            row = data.rows[i]
            chosen.append(
                dict(index=i, scene=row["scene"], frame=frame, track_id=row["track_id"])
            )
        records[split] = chosen
    return records


@torch.no_grad()
def render(plan, device):
    decision = json.loads((ROOT / "confirmation_validation.json").read_text())
    assert decision["proceed_to_fresh_evaluation"]
    models = {
        source: load_student(42, source).to(device).eval()
        for source in ("vkitti", "real")
    }
    scores = []
    for split, records in plan.items():
        data = (
            GeometryData("test")
            if split == "test"
            else RightCameraData(
                "data/vkitti2_view30right_holdout"
                if split == "view30right"
                else "data/vkitti2_overcast_holdout"
            )
        )
        samples = []
        for record in records:
            x, truth, valid, _ = data[record["index"]]
            raw = x[None, :5].to(device)
            v = valid[None].to(device)
            predicted = {
                source: centre(model(raw), v)[0].cpu().numpy()
                for source, model in models.items()
            }
            measured = truth.numpy()
            mask = valid.numpy() > 0
            road_error = abs(predicted["vkitti"] - measured)
            real_error = abs(predicted["real"] - measured)
            samples.append(
                (
                    x[:3].numpy().transpose(1, 2, 0),
                    mask,
                    measured,
                    predicted,
                    real_error - road_error,
                )
            )
            scores.append(
                dict(
                    split=split,
                    **record,
                    road_mae_m=float(road_error[mask].mean()),
                    real_mae_m=float(real_error[mask].mean()),
                )
            )
        limit = max(
            float(np.quantile(abs(truth[mask]), 0.98))
            for _, mask, truth, _, _ in samples
        )
        fig, axes = plt.subplots(4, 5, figsize=(12, 10))
        for row_axes, sample, record in zip(axes, samples, records):
            rgb, mask, truth, predicted, change = sample
            row_axes[0].imshow(rgb)
            maps = (truth, predicted["vkitti"], predicted["real"], change)
            for j, value in enumerate(maps, 1):
                row_axes[j].imshow(
                    np.ma.masked_where(~mask, value),
                    cmap="coolwarm",
                    vmin=(-0.25 if j == 4 else -limit),
                    vmax=(0.25 if j == 4 else limit),
                )
                row_axes[j].set_facecolor("#e4e4e4")
            for ax, title in zip(
                row_axes,
                (
                    f"RGB; frame {record['frame']}",
                    "GT centered shape",
                    "Extra-road fusion",
                    "Real reprojection fusion",
                    "Absolute-error change",
                ),
            ):
                ax.set_title(title, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(
            f"{split}; seed 42; shared shape scale +/-{limit:.2f} m\nError change scale +/-0.25 m; blue = lower error with real data. Fixed frame selection.",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.4)
        fig.savefig(ROOT / f"qualitative_{split}.png", dpi=200)
        plt.close(fig)
    (ROOT / "qualitative_scores.json").write_text(
        json.dumps(scores, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.device == "cpu" else 4)
    torch.backends.cudnn.allow_tf32 = False
    path = ROOT / "qualitative_plan.json"
    if args.plan_only:
        plan = dict(
            rule="Largest valid vehicle at four fixed evenly spaced frames; no model errors used",
            frames=FRAMES,
            conditions=selection(),
        )
        path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(json.dumps(plan))
    else:
        render(json.loads(path.read_text())["conditions"], args.device)


if __name__ == "__main__":
    main()
