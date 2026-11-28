# Frozen-model 400-frame confirmation

The 400 new frames exclude all original 80 IDs. Sampling, 12 checkpoint hashes,
unchanged eligibility rules and success criteria were recorded before new-image
access. No training, checkpoint selection or parameter changes took place.

Evaluation finished on 627 cars in 264 images with 279410 measured laser pixels.
Mean centered shape MAE/m: original .3161881835, no auxiliary .3137373449,
extra road .3136076096, real-car reprojection .3105751593. All three seeds improve
over both matched controls. Image-cluster 95% intervals for real minus control:
none [-.0040839901, -.0023124653], extra road [-.0038972774, -.0022302953].
The prospective confirmation rule passes. `verification.json` independently
checks sampling, checkpoint hashes, same-instance scoring and bootstrap results.

The English/Chinese sources, full Chinese Markdown and overview include the new
cohort separately from the original pilot. Old v12 PDFs and sources are archived
in `paper_before_v13/`. Compilation and rendered review evidence belong here.
No training is running or scheduled. Automatic shutdown was cancelled when the
user continued; do not re-arm without a new request. There is no active goal-tool
objective in this continuation.

Reproduce scores with `scripts/kitti_confirmation_v13.py score`, then audit/report
with `scripts/report_kitti_confirmation_v13.py`. Do not rerun the paper-update
script unnecessarily; the new paper sources are already saved.

Final delivery verified: delivery_audit.json passed; both PDFs are 5 pages with zero warnings and all rendered pages reviewed. No Python jobs remain running.
