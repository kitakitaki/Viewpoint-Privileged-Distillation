# Active external-baseline and strong-prior study

User explicitly authorized both the external comparison and matched retraining
on Depth Anything. No active goal tool; shutdown remains cancelled. No subagents.

Stage A is complete. `external/final_analysis.json` and `阶段报告_中文.md` compare
the same 627 cars/264 images/279410 laser pixels at native coordinates, without
test-GT scale/shift fitting. Absolute/shape MAE in metres:
DepthNet 2.942395/1.385049; existing v12 three-seed pipeline
2.549877/.330036; DA-V2 Metric Small 2.177104/1.434233; DA Base
2.144031/1.288819. Native deployment residual paste differs from v13's crop
shape-only sampling (.310575); these are explicitly separated in the paper.

Official source commit and weight hashes are in official_sources.json. Code is
under third_party/depth_anything_v2, 99MB Small and390MB Base under
data/pretrained/depth_anything_v2. OpenCV headless4.10 installed without deps.
Official DA outdoor training list contains both Scene18 and Scene20. Virtual
scores are in-domain diagnostics, KITTI is the main external audit.

Long unified-exec session65228 is a sequential PowerShell pipeline:
1. prepare_depth_anything_v14.py -> prepare_road.log
2. prepare_reprojected_real_v12.py --depth-model dav2-base
   --run-root runs/depth_anything_v14/real_preparation
   --data-root data/depth_anything_v14/real -> prepare_real.log
3. train_strong_prior_v14.py -> training.log
Every stage guards exit codes. Inspect processes/logs before any resume;
do not restart a live process. DA full-frame cache is reused on resume.

New RoadData replaces only D0, retains original RGB/mask/GT and split. Real
rendering retains original v12 geometry/order; original renderer gained optional
CLI roots and DA backbone, legacy defaults unchanged. Existing frozen v12 source
snapshots remain historical evidence. New data stays under data/depth_anything_v14.

Training: zero-initialized additive residual preserves DA's initial shape.
residual_initialization_check.json verifies exact0 prior error and finite nonzero
training gradient on real cached training crops. Same small architecture, 15ep,
seed42/7/123, teacherB/teacherD, direct/studentB/studentD, aux_none/aux_vkitti/
aux_real =24 runs. Students initialize from new B. Primary16/aux8, LR.0003/head
.0001, KD geometry.1/affinity.5, relative shape.1, view head.05. Fusion.25 fixed.
Shared distance module also starts at zero, selected by Scene18 mean error.
All checkpoints allow epoch0; KITTI never chooses parameters or checkpoints.

After all24 complete.json files exist, run evaluate_strong_prior_v14.py. It
scores original KITTI reference pixels, both native residual mean preservation
and common distance-head modes, plus mean-only control; 5000 image-cluster
paired draws; exports18 five-channel student branches and CPU parity checks.
This evaluator is written/compiled but has not run yet. Complete report, strong
result table and inference entry point still need implementation/verification.

Paper Stage A table8 has been inserted into English/Chinese sources, added DA-V2
reference7, overview and full Chinese Markdown. Source consistency passes12
equations/8tables/7refs. Existing PDFs still pre-v14; rebuild both at finalization.
Old v13 PDFs/sources archived in paper_before_v14. Old v13 delivery audit refers
to that historical archive after current source updates. Chinese generator has
table9/ref strongv14 ready, no strong result table exists yet. Use LaTeX/PDF
skills and source-digest-safe build wrapper; Chinese build/publish before English.

Remaining: finish caches/training; evaluate/export strong models; implement
independent RGB inference using official DA prior; useful fixed-case visualization;
write complete results/report/reproduction instructions, sync both papers and
overview; build/render/check PDFs and save new delivery audit. Preserve every
positive/negative arm. Report stage outcomes promptly. Do not re-arm shutdown.

Implementation update: all evaluation/export/RGB/report/dense/audit scripts are now written and compiled. Long sessions:65228 cache->training;48485 finish worker waits24 complete markers then evaluates/exports and runs RGB demo;63097 (replaces1022) finalizer waits RGB inference.json, then dense Scene20 diagnostic, full report/source synchronization, bilingual builds. finalizer.ps1 has UTF8 BOM for Windows PowerShell Chinese output path. All GPU stages are sequential except initial brief concurrent Small/Base inference, which completed successfully.

Strong evaluator now recovers original full detector masks (same scores/boxes/pixel counts), centers residuals at native mask resolution and records clipping-related mean drift. It also includes a flat-car control assigning the DA mask mean. Evaluation protocol is frozen separately in evaluation_protocol.json, including source hashes; do not silently alter it after scores open. Deployment class is isolated in strong_prior_network_v14.py to avoid importing training geometry; CPU export parity uses this actual standalone class. RGB entry import independence passed. strong_input_checks.json validates all road RGB/masks and all466 real RGB/masks/Z/valid/angles/order identical to legacy caches, only D0 changed.

Stage1 external results/chart/report are complete. English/Chinese sources now table8, references7; Chinese Markdown refreshed. report_strong_prior_v14.py will add method2.7 with2equations (total14) and table9 (incl flat baseline), all main/secondary comparisons and Chinese report. It still needs to incorporate dense results in report (dense JSON exists only after finishing), create final strong comparison chart, and update abstract/conclusion appropriately from actual results. Avoid re-running report script after hand edits without preserving them. Finalize ps1 auto builds sources but does not render/review; do that manually after actual completion and fix any strict build warnings. audit_delivery_v14.py is written, awaits rendered review JSON. Expected equations14/tables9/refs7; PDFs must be<=6pages. Existing PDFs remain pre-v14 until finalizer succeeds.

Current training is still first seed: teacherB .299241 val, teacherD .300066; direct .193622, B-student .201213, D-student .195357. aux_none complete; aux_vkitti complete; aux_real active aroundepoch6 on last read. Do not draw final inference from one seed or use KITTI to adjust training. Plan retains all24 branches,3seeds,15epochs, both mean modes. Source training hash unchanged since it started; frozen source under frozen_sources. Main default is mean_mode preserve_mean (a=0); secondary common distance head validated from2.827730 initial to.903075 val. It is shared across shape arms. No new goal and no shutdown re-arming.

Latest continuation: seed42 and seed7 all8 branches complete (16/24). Seed123 is now running, last seen teacherB epoch14. Main GPU pipeline session65228 / PythonPID44596; finish worker session48485 / PythonPID40032; finalizer session63097. Do not start duplicate workers. CPU fixed-fusion validation seed42 completed (real .19442535, road .19325307, none .19451451, direct .19360867, D .195354); seed7 is running in session16444, output validation_seed7.log/json. Validation reporting does not change training or coefficients.

Report implementation is now extended: dense native scores (including a flat-car control), a strong_comparison.png chart, normalized shape/order table, all bootstrap comparisons, raw checkpoint validation table, bilingual abstract/conclusion rewritten from actual final results, and a fully refreshed Chinese overview. All scripts compile. Dense scores and common helper metrics now center in float64; a constant-depth normalized-shape precision check passed. Updated evaluation_protocol source hashes were saved BEFORE opening any strong-model KITTI scores. Do not change those frozen evaluator files after scoring.

New manual step after RGB demo: run scripts/render_intermediates_v14.py to create rgb_only_demo/vehicle_stages.png (RGB, mask, prior, D-student shape, real branch shape, fused shape, native correction, final). The existing finalizer does not call this script. It still runs dense -> report -> check bilingual -> Chinese Markdown -> Chinese PDF -> English PDF automatically. Render/inspect every final PDF page afterwards and write paper_review/visual_review.json before audit_delivery_v14.py. If strict warnings or >6pages appear, fix both source languages and rebuild in the same order. All prior shutdown cancellation remains in force.

USER UPDATE 2026-11-27 23:09 China time: explicitly requested enabling completion-triggered shutdown again. Created the current v14 goal (see runs/automatic_shutdown/active_goal_v14.json). Archived stale v12 completion proof and prior settings under archive_before_v14_20261127_230909; reconfigured objective to the current24training/evaluation/papers delivery goal. MonitorPID46088 is now ARMED, enabled=true, phase=waiting, countdown120seconds. Five guard self-tests passed with no shutdown/marker created. New request overrides previous no-rearm instruction. audit_delivery_v14.py now checks that monitor is waiting on this exact current goal and that no completion marker exists. AFTER all deliverables are verified, mark actual goal complete, save actual tool result as runs/automatic_shutdown/completion_evidence.json, invoke task_shutdown.ps1 -Action Complete -Evidence that file, and report saved outputs before normal shutdown. Do not mark complete just because training ends.

V14 COMPLETED AND VERIFIED: all24training branches15epochs; same627cars/264images/279410points;18five-channel exports; both independent RGB mean modes passed. Base raw absolute/shape2.144031/1.288819; real preservation2.199081/.396164; real shared distance1.426525/.396154. Real shapes beat none/road by1.123/1.059percent in all3seeds. D distillation worsens direct/B shape by.573/.976percent. Old pipeline native shape .330036 remains lower, absolute2.549877. No parameter or model selection on KITTI. Scene20 dense3942car observations reported separately.

The sole scoring implementation fix was np.int64 improved_seeds -> Python int for JSON writing; pre-fix source archived and explicit post-scoring repair metadata saved in evaluation_protocol.json. Restarted finish worker session30019 completed evaluation/export/RGB; finalizer63097 completed dense/report/first builds. Final manual pagination rebuild session20942 completed: English6pages with balance package, Chinese5pages with1.05linespread, zero warnings. All11final pages visually reviewed; English1-5 pixel hashes unchanged from pre-balance inspection. visual_review.json saved and audit_delivery_v14.py passed (delivery_audit.json verified=true). New shared RGB example also passes audit. Full Chinese report, overview, both LaTeX papers and Chinese Markdown synchronized; STAGE_REPORTS appended.

Remaining only: mark actual current goal complete using goal tool; save actual returned result as runs/automatic_shutdown/completion_evidence.json; invoke task_shutdown.ps1 -Action Complete -Evidence that file; confirm countdown and immediately report results/artifacts before shutdown. The user requested this explicitly. Do not start more training or rewrite verified manuscript sources.
