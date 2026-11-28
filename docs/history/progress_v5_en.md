# Viewpoint-Privileged Teachers for Angle-Free Vehicle Depth Shape

Final update, 25 November 2026. Rounds v5 and v6 completed 36 trainings. Teacher privilege yields a reproducible advantage, and the selected angle-free student improves shape MAE by about 3% over direct supervision. Its extra gain over matched no-angle distillation is about 1.5%, shrinking to 0.16% in predicted-mask inference. The current route is ended after the predeclared practical targets were missed and two centered-feature refinements failed to improve validation.

The final unscored heading check uses Scene20 / 15-deg-left / Camera_0, with 4118 vehicle observations. Mean direct/B/D shape MAE is 0.323568/0.323313/0.317679 m. The D-minus-B track-cluster interval is [-0.011058, +0.000432] m. The preceding recipe was retained on Scene18 before evaluating this view. Full results and the route decision are synchronized into `paper.tex`, `paper_zh.md` and the Chinese overview. The following notes retain the chronological experiment record.

The current question is whether viewpoint-conditioned dense geometry can be transferred to a student that receives RGB, coarse depth and a vehicle mask, with no observation-angle input at inference. The student predicts mean-centered visible depth shape in metres. Vehicle distance uses the same frozen offset module across methods.

Two GlobalShapeNet teachers use matched training: B receives zero angle channels; D receives the true horizontal observation angle as cosine and sine maps. Both train for 15 epochs with batch size 16 and AdamW learning rate 0.0003. Training uses Scene01/02/06, validation uses Scene18, and exploratory evaluation uses Scene20 left camera, with 3382/995/3942 crops. Checkpoints minimize validation shape MAE.

| Seed | B validation | D validation | B evaluation | D evaluation |
|---|---:|---:|---:|---:|
| 42 | 0.260166 | 0.186369 | 0.382366 | 0.253696 |
| 7 | 0.252301 | 0.183667 | 0.364694 | 0.281942 |
| 123 | 0.238965 | 0.186153 | 0.352607 | 0.246055 |
| Mean | 0.250477 | 0.185396 | 0.366556 | 0.260564 |

All errors are instance-averaged, mean-centered depth MAE in metres. The privileged teacher reduces mean evaluation error by 28.9%, improving in all three seeds. On the seed-42 teacher, validation error is 0.186369 with correct angles, 0.272108 with zero angles, 0.309640 with opposite angles, and 0.304201 with shuffled angles.

The student comparison starts with direct depth supervision, distillation from B, distillation from D, and D-based transfer of spatial depth differences. All student depth objectives, capacities and training budgets are matched. Structured losses will use a corresponding B-teacher control. Teacher-weight initialization is the next refinement if direct transfer is insufficient on validation.

The operational target is at least 5% lower three-seed mean MAE than a matched student baseline, at least 2% lower than matched B-teacher distillation, improvement in a majority of seeds, and improvement in an additional camera view. Scene20 right camera provides 3953 valid crops from 837 frames and is reserved until the final recipe is frozen. This is an additional view of the same scene. Student recipes are selected using Scene18 only.

The previous auxiliary-angle study is archived in `runs/aux_angle_v4`; this round tests dense geometric supervision rather than an auxiliary angle-prediction loss.

The first cold-start seed-42 pilot gives validation MAE 0.247513 for direct depth supervision, 0.244495 for B-teacher output distillation, 0.243816 for D-teacher output distillation, and 0.240042 for D-teacher output plus spatial-difference distillation. The latter measures differences at offsets 4, 8 and 16 pixels. Teacher-weight initialization is now running with matched B and D controls.

View coverage is strongly imbalanced: the -90 to -45 degree interval contains 69 training crops and 661 validation crops. A subsequent matched reflection study will flip RGB, reference shape, mask and teacher geometry together. Student inference inputs are unchanged.

The matched initialization pilot is complete. Validation shape MAE is 0.251202 for B initialization with measured depth, 0.236573 for D initialization with measured depth, 0.247084 for B initialization with B output distillation, and 0.226190 for D initialization with D output distillation. Both initialization arms allocate 15 teacher and 15 student epochs. The D-based output student improves by 8.5% over matched B distillation. Reflection alone brings the direct-supervision validation baseline to 0.201045; the next comparison evaluates structured transfer and teacher initialization with this stronger augmentation baseline.

The completed cold-start reflection comparison gives validation MAE 0.201045 for direct supervision, 0.187588 for B structured distillation, and 0.175311 for D structured distillation. With teacher initialization and reflection combined, the corresponding errors are 0.162767, 0.172836, and 0.174087. The stronger direct-supervision baseline therefore motivates another transfer refinement. Its three-seed validation scores are 0.162767, 0.173515 and 0.167230.

The new spatial-feature experiment initializes both students from B visual weights. Frozen B or D teachers process the augmented image online, supplying depth geometry and intermediate features at the 8-by-8 bottleneck and 16-by-16 decoder stage. A masked cosine feature objective uses training-only 1-by-1 adapters, alongside the same depth and spatial-difference losses. Horizontal reflection maps KITTI observation angle to pi minus alpha: cosine changes sign and sine is unchanged. Student inference remains angle-free.

Online feature transfer gives validation MAE 0.210388 for B and 0.173279 for D. On 64 fixed random training crops, teacher reflection increases B error from 0.148742 to 0.287753 and D error from 0.126386 to 0.295623. We therefore retain original-view teacher predictions and transport the supervision into the reflected student coordinates.

Shared B visual initialization with cached structured transfer gives D MAE 0.163143 at weight 0.5. At weight 0.1, B gives 0.162606 and D gives 0.161684. The final pilot transports teacher spatial affinities, using normalized feature inner products so that channel bases need not match. Recipe selection remains on seed-42 Scene18 validation, followed by seeds 7 and 123 and a single frozen two-camera evaluation.
