# Frozen validation protocol — December 2, 2026

Frozen before generating this campaign's outcomes. Prior analyses are exploratory. This campaign tests a fixed candidate on starts unused by prior controlled grasp pilots and the 168-run study; recorded demonstrations for these starts were previously inspected.

Select six starts per feedback group, evenly spaced by index within geometry-eligible unused episodes from the original selection manifest. Exclude original 24 starts and all pilot starts demo_0,5,...55. Use the same saved first geometry-eligible frame. No selection by health or outcome. Reset health=100 for all branches.

12 starts × targets 0.024, 0.022, 0.020, 0.018 m per finger × rates 0.010, 0.040 m/s = 96 branches. Same verified reduced scene, refreshed controller, ramp command, 1 s hold, 2 s 8 cm lift. No scene/physics or controller tuning. Ramp duration varies; do not claim an isolated speed effect.

Primary outcome: phase-local ramp-plus-hold loss, continuous and binary ≥1. Secondary: hold and lift loss with starting-health/saturation visible; total loss and sustained lift≥5 cm. Report thresholds 0.1/5 and alternate impact-time convention. Analyze all branches primarily, successful-lift subset descriptively. Do not remove failed runs except numerical failures, which must be reported.

Primary scores (larger means more damage): P95 Cartesian arm jerk, mean max(aperture−2*commanded per-finger target,0), and command tightness (negative target). Normalized jerk is secondary, using L≥1 mm and common eligible subsets. Peak quasi-static force is a privileged diagnostic, not independent label validation. Keep definitions and 20 Hz sampling unchanged.

Report all 96 pooled, known targets (24/20 mm), new targets (22/18 mm), and each of eight target/rate cells. For every cell give positive counts and number of starts. Undefined AUC is missing, not 0.5 or perfect. Primary ranking comparisons: discrepancy minus raw jerk and discrepancy minus command tightness AUC, with 2,000 paired bootstrap resamples of whole starts. Report valid bootstrap counts. Per-cell comparisons are descriptive and use the same fixed score direction. Macro-average only informative cells and disclose exactly which cells qualify. No primary claim based solely on pooled AUC when within-setting evidence is absent.

Severity models are supplementary: fixed ridge alpha1 using training-only standardization and clipping[0,100], trained on the original168 phase-matched records. Compare raw jerk, arm features, arm+gripper, and arm+gripper+load using the already defined feature lists. Command baseline: linearly interpolate old mean phase loss across target positions at each rate, using targets0,20,24 mm (new18/22 are within this range). No new-fit/model selection on validation outcomes. Report MAE by target regime with start-cluster intervals for paired errors.

Stop after96 valid runs and verification; preserve failures and report them. No adaptive target sweep, direction reversal, threshold optimization, or favorable-case replacement. This is within-task/controller validation, not new-task or real-world generalization and not an early-warning test.
