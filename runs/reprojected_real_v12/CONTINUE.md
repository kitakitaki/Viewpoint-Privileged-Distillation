# Final delivery state

Historical v12 completion record. After the user's next continuation, shutdown
was cancelled and the same frozen models were confirmed on 400 additional KITTI
frames. See `../kitti_confirmation_v13/实验报告_中文.md` and `verification.json`.
The pre-update papers and PDF manifests are archived in
`../kitti_confirmation_v13/paper_before_v13/`; the v12 delivery audit refers to
those historical paper versions. The current paper includes the new cohort.

All research and verification jobs finished. The final evidence is in
`delivery_audit.json`: verified depth and pose interpretation, 18 training cars
and 466 views across all 16 angle bins, matched pretraining/adaptation records,
nine complete confirmation branches, all exported models, direct exported-model
RGB inference, and synchronized bilingual papers/reports.

The v12 real-road KITTI diagnostic improves in all three seeds against both
matched controls: mean shape MAE .343654633 m versus .346884881 (no auxiliary)
and .346654474 (extra road). The same report preserves the virtual-road,
predicted-mask and full-image negative results. These findings are scoped to
measured car shape; all comparisons remain available for review.

English and Chinese PDFs have 5 pages each and zero compile warnings. Their
rendered-page review and hashes are in `paper_review/visual_review.json`.
Reproduction instructions: `README_reproduce_中文.md`.

No further training is scheduled. HUGSIM inventory was a read-only data lead;
its reconstructed assets were not downloaded or used in the experiments.
Completion shutdown follows the actual goal-tool evidence procedure in AGENTS.md.
