"""Inspect accepted scanner supervision and relative camera-orbit coverage."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from realcar_transfer_v7 import RealData, RUN


def main():
    groups = defaultdict(list)
    summaries = {}
    examples = []
    for split in ("train", "val", "test"):
        data = RealData(split)
        names = {r["car"] for r in data.rows}
        summaries[split] = dict(crops=len(data), cars=len(names))
        for i, row in enumerate(data.rows):
            groups[row["car"]].append(row)
        assert not any(
            names & set(summaries[s].get("identities", []))
            for s in summaries
            if s != split
        )
        summaries[split]["identities"] = sorted(names)
        # Pick two deterministic vehicles per split, at their median capture.
        for name in sorted(names)[:2]:
            ids = [i for i, row in enumerate(data.rows) if row["car"] == name]
            i = ids[len(ids) // 2]
            examples.append((split, data.rows[i], *data.raw(i)))
    vehicles = []
    for name, rows in sorted(groups.items()):
        positions = np.array([r["camera_position"] for r in rows])[:, [0, 2]]
        centre = positions.mean(0)
        angles = np.sort(np.arctan2(*(positions - centre)[:, ::-1].T))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        vehicles.append(
            dict(
                car=name,
                split=rows[0]["split"],
                views=len(rows),
                approximate_orbit_span_degrees=float(360 - np.rad2deg(gaps.max())),
            )
        )
    quality = dict(
        splits=summaries,
        vehicles=vehicles,
        median_approximate_orbit_span_degrees=float(
            np.median([r["approximate_orbit_span_degrees"] for r in vehicles])
        ),
        mean_confident_mask_fraction=float(
            np.mean(
                [
                    r["valid_pixels"] / r["mask_pixels"]
                    for rows in groups.values()
                    for r in rows
                ]
            )
        ),
        camera_angle_interpretation="Capture orbit around each trajectory centroid, not labeled vehicle-front observation angle",
    )
    (RUN / "supervision_audit.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )
    fig, axes = plt.subplots(
        len(examples), 4, figsize=(10, 2.2 * len(examples)), squeeze=False
    )
    for i, (split, row, x, z, valid) in enumerate(examples):
        x, z, valid = x.numpy(), z.numpy(), valid.numpy().astype(bool)
        shape = (z - z[valid].mean()) / max(z[valid].std(), 0.02)
        axes[i, 0].imshow(x[:3].transpose(1, 2, 0))
        axes[i, 1].imshow(
            np.ma.masked_where(~(x[4] > 0), z), vmin=0, vmax=6, cmap="magma"
        )
        axes[i, 2].imshow(
            np.ma.masked_where(~valid, shape), vmin=-2, vmax=2, cmap="coolwarm"
        )
        axes[i, 3].imshow(valid, vmin=0, vmax=1, cmap="gray")
        axes[i, 0].set_ylabel(split)
        axes[i, 3].set_title(
            f"{row['valid_pixels'] / row['mask_pixels']:.0%} confident"
        )
    for ax, name in zip(
        axes[0],
        ("RGB", "Scanner Z / 1000", "Normalized measured shape", "Supervision pixels"),
    ):
        ax.set_title(name)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(RUN / "scanner_supervision_examples.png", dpi=150)
    plt.close(fig)
    print(
        json.dumps(
            {
                s: {k: v for k, v in r.items() if k != "identities"}
                for s, r in summaries.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
