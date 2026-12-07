# Frozen main-study protocol — November 30, 2026

Frozen before the main comparisons and 168-run campaign. The design is informed by the previously reported pilot and is exploratory, not preregistered or evaluated on untouched data.

## Recorded data

All 60 unique episodes. Primary outcome: original starting-minus-final egg health. Secondary: loss within the measurement window; binary cutoffs 0.1, 1, 5. Collection condition is a covariate/stratum, not a randomized treatment. Operator/session independence is unknown.

Anchor: first recorded frame with end-effector–egg distance ≤0.03 m and aperture closing speed >0.005 m/s. Aperture is qpos[0]−qpos[1]. Define the anchor without health. Primary window: [anchor−0.5 s, anchor+1.5 s], requiring full coverage. This is a concurrent association analysis, not an advance-warning detector. Compute derivatives within the selected window.

Three candidates: 95th percentile Cartesian jerk magnitude, positive relative radial approach speed, and positive aperture-closing speed. Baselines: mean Cartesian speed, minimum distance, feedback indicator. All use the same window. Report rank correlations, pooled and within feedback strata, with 2,000 episode-bootstrap replicates and 95% percentile intervals. Continuous loss is primary; AUC at binary cutoffs is descriptive.

Incremental analysis: ridge regression with alpha=1, unpenalized intercept, training-fold standardization, predictions clipped to [0,100]. Compare intercept-only, feedback-only, speed+distance+feedback, and baseline plus each candidate separately. Five fixed folds stratified by feedback and damage≥1; seed 2832026. Report paired out-of-fold MAE differences with conditional episode-bootstrap intervals. These intervals do not include full model-refitting variability. Repeat at four further fold seeds as sensitivity, without selecting the best seed.

Sensitivity: shorter [−0.25,+0.75] and longer [−1,+2] windows; 10 Hz instead of 20 Hz; three-frame causal moving-average smoothing before differentiation. Keep actual time units and report eligibility. Also report associations with within-window loss and original damage-model rescoring. These do not redefine the primary result.

Structured trace audit: 20 cases selected across feedback condition, primary jerk above/below pooled median, and damage≥1, by a fixed round-robin over available cells and episode IDs. Show all health/kinematic/contact traces. Single-assistant state-trace review; not independent human annotation or inter-rater validation. No causal attribution from individual recorded traces.

## Simulator

Select 12 geometry-eligible starts from each feedback group by evenly spaced indices in numerically sorted episode IDs. Eligibility: first frame at distance <0.015 m and aperture >0.065 m. This is 24 matched starts, not an independent test dataset. Keep pilot overlap visible. Do not select by health or successful lifting. Restore physical state and initialize health=100 for every branch.

Six active conditions: per-finger target positions 0.024, 0.020, 0 m × per-finger ramp rates 0.010 and 0.040 m/s. Ramp starts from mean absolute recorded finger position. After reaching the target, every active condition receives the same 1 s hold and 2 s upward lift (8 cm end-effector goal). Log ramp, hold and lift damage separately. Ramp lengths differ, so rate contrasts concern these whole control schedules, not an isolated causal effect of velocity at equal exposure. Seventh condition: open target 0.040 m, 1 s hold, 2 s lift. Total: 24×7=168 runs. No tuning after examining results.

Use the verified reduced scene and upstream OSC controller, with corrected position-gripper mapping and refreshed controller state. No per-frame state restoration. Save full 20 Hz traces, numerical validity flags, original-start health, omitted assets and versions.

Outcomes: total continuous loss; phase-specific loss; final benchmark-style counter-relative height≥0.05 m; stricter lift≥0.05 m above initial egg-center height sustained over the last 0.25 s; safe useful lift = stricter lift and loss<1. Record clearance loss after an achieved lift as a geometric drop proxy, not a directly observed slip label. Counter surface is 0.92 m, checked against saved XML.

Metrics: same three candidates plus speed/proximity, during ramp+hold and over the full run. Primary mechanistic comparison uses successful lifts and matched starting states. Report phase durations; do not treat variable-length full-run jerk as an exposure-matched comparison. Also compute a fixed hold-phase metric window for matched-duration comparisons. Bootstrap whole starting episodes, preserving all seven branches, 2,000 times. Report within-condition variation and macro-average within-start AUC where both outcome classes exist. Classify uninformative/constant strata explicitly.

Damage sensitivity: retain original backend convention (impact finite-difference denominator 0.005 s). In parallel score the identical trajectory with denominator 0.05 s; this is an alternate model convention, not validated physical truth.

These are scripted control variants, not learned models. No human-safety, real-world-breakage, general deployment-safety or harm-prevention claim follows. Anka's requested transfer/human-harm discussion remains conceptual. The course's 2–3-model requirement is unresolved.
