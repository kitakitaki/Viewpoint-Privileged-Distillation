# KITTI subgroup analysis

[Recorded results](summary.json) cover the original 540 eligible vehicle observations and the 520 remaining after excluding the five real drives used to construct the Virtual KITTI 2 scenes. The second cohort has 24 contributing drives, 215 images with eligible vehicles and 246556 laser reference pixels. The scene-to-drive mapping is in the JSON field `clone_drives`. Excluding these drives is a separate check from excluding the 28 raw drives in the DA metric validation list.

Run the following from the checkout root in the project Python environment.

    python -m revision.kitti_subgroups

The command writes `artifacts/kitti_subgroups/replayed.json`. It reads the archived per-vehicle scores, verifies their hashes and vehicle identities, and recomputes paired seed intervals, seed-and-drive bootstrap intervals and distance-bin means. Negative paired differences favor the angle-conditioned teacher. All depth differences in the JSON are in metres.

The [distance manifest](../../data/manifests/kitti_reference_depths.csv) records the mean measured laser depth in metres over the fixed reference pixels for each vehicle, and the SHA256 of its original reference cache. Its rows align with the [vehicle selection](../revision_v15/kitti/vehicles.json). The original cohort has 92 observations below 10 m, 246 in [10, 20) m, 202 in [20, 40) m and none at or beyond 40 m. Each vehicle receives equal weight within its bin. The `sources` field lists the hashes of the score files, manifests and analysis code used for the replay.
