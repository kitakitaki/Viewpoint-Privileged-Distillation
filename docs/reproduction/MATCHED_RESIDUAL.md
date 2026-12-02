# Matched residual refinement

Both frozen depth priors now feed the same additive-residual shape architecture.
The ResNet-18 branch trains fresh angle-free and angle-conditioned teachers,
then direct, angle-free-KD and angle-KD students. Three seeds are 42/7/123.
The existing DA residual checkpoints are held fixed.

The shared implementation is `train_strong_prior_v14.train`, with the weak
prior's unchanged crops and targets supplied by `height_aligned_real_v11.RoadData`.
The optimizer, 15-epoch cosine schedule, student initialization, teacher transport
and loss coefficients follow that implementation. Changes relative to the old
weak direct-shape runs include the training recipe, so old/new weak differences
are not a parameterization-only ablation.

Run after the existing dataset/geometry/prior preparation in a new workspace:

    python reproduce.py run residual --workspace workspaces/paper

The current complete recipe also includes this stage:

    python reproduce.py run current --workspace workspaces/paper

For an existing local dataset/cache checkout, keep outputs in a separate location:

    python -m revision.residual --run-root workspaces/residual_v17/runs/residual_v17 --stage all

Use `--stage core` for the fifteen teacher/student runs and the native-image
core comparisons. Use `--stage auxiliary` afterward for the fifteen matched
auxiliary runs and full comparisons. Completed models and evaluations are reused.

Outputs include a sealed protocol and sources, dataset/gradient preflight,
per-epoch histories, checkpoint hashes, `core_report.json`, complete
`paper_tables.json`, per-vehicle results and Chinese phase reports. The CLI also
exports teacher evidence and per-seed CSV through `revision.residual_evidence`.
Its last command generates the paired KITTI illustrations through
`revision.qualitative`, after the matched weak-prior checkpoints exist.
No original
experiment directory is overwritten. The native KITTI and paired Scene20 masks,
reference points and metric definitions stay fixed; KITTI is not used for tuning.

Training uses cuDNN TF32 as in the original DA main recipe; evaluation disables
it as in the recorded native-pixel comparisons. Historical DA raw/no-angle
auxiliary controls retain their recorded runtime settings and checkpoint hashes.

RGB inference loads `runs/residual_v17/weak/studentD_seed*/best.pt` and
`aux_real_seed*/best.pt` for the ResNet-18 prior. Both prior routes deploy the
same five-channel residual architecture. The DA checkpoints remain in their
original `runs/depth_anything_v14` locations.
