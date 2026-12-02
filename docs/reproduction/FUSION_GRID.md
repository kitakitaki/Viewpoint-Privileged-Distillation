# Output-fusion weight selection

The two trained students are fixed. Evaluate
`shape = (1 - eta) * main_shape + eta * real_shape`
for 101 coefficients from 0 to 1, with step 0.01. This does not train any model.

For each prior, select one coefficient minimizing the mean Scene18 validation
shape MAE over seeds 42/7/123. The metric first averages valid pixels within each
of the 995 vehicle crops, then gives equal weight to vehicles and seeds. The
deployed five-input models and evaluation arithmetic match the recorded study.
Signed branch errors are cached once; centering is linear, so the grid needs
only weighted sums and MAE reductions. Direct-output/error-cache equivalence is
checked at endpoints and interior coefficients.

Run from a prepared experiment workspace or the author's cache checkout:

    python -m revision.fusion_grid --study-root runs/direct_v18 --run-root workspaces/fusion_grid_v19/runs/fusion_grid_v19
    python -m revision.fusion_grid_test --study-root runs/direct_v18 --run-root workspaces/fusion_grid_v19/runs/fusion_grid_v19

The second command freezes the saved validation choice before evaluating the
same KITTI vehicles, predicted masks and laser pixels as the paper. It also
evaluates the real-adapted student alone. KITTI does not select the coefficient.

`runs/fusion_grid_v19` contains the released grid CSV, selection, test records,
source snapshots and Chinese report. Large cached tensors are local files.
The selected real-student weights are **0.37 for ResNet-18** and **0.44 for DA**.
An optional diagnostic selects 0.39 when one shared coefficient is required for
both priors; the primary selection is separate for each prior.

Use the explicit inference parameter after training:

    python reproduce.py infer --workspace workspaces/paper --prior resnet18 --image /path/to/image.png --fusion-weight 0.37 --output artifacts/weak-grid
    python reproduce.py infer --workspace workspaces/paper --prior da --image /path/to/image.png --fusion-weight 0.44 --output artifacts/da-grid

The CLI's default remains the archived paper setting of 0.25. Its inference
metadata records the requested coefficient. No archived result or existing
manuscript is rewritten by these commands.
