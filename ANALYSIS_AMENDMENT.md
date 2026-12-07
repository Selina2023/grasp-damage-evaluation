# Analysis amendment — November 30, 2026

The user explicitly authorized revising definitions as evidence arrives. The frozen 168-run simulator campaign is unchanged. Preserve the original analysis as a diagnostic, not as a validated primary grasp-phase analysis.

The original closure-centered window covers new loss ≥1 in only 4/60 episodes, and 25 episodes already have loss ≥1 before it starts. Inspection of all 20 selected traces reveals distinct timing: some damage occurs during the approach while the gripper remains open, and some develops later during closing/holding or lifting. A short closure-centered window cannot represent both hazards. This is a construct-coverage issue, not a reason to tune the window for the largest correlation.

Revised analysis reports separate geometry/command-defined phases and phase-specific health changes:

- Start of execution: first end-effector step speed >0.01 m/s (otherwise start of record).
- Closure onset: first frame near the egg (distance ≤0.03 m) at which the position-control command exceeds −0.99 (open is −1). If absent, record missing; do not use health to choose a substitute.
- Lift onset: first egg-center height ≥0.97 m at/after closure (0.92 m counter plus official 0.05 m criterion).
- Approach: execution start through closure onset; grasp: closure through lift onset; lift: lift onset through episode end. Half-open increment accounting assigns each health decrease exactly once; a shared boundary observation is permitted for derivative estimation. Also report the whole execution for comparison.

Compute phase-local 95th-percentile jerk, RMS jerk, maximum jerk, 95th-percentile acceleration, and dimensionless integrated squared jerk `T^5/L^2 * integral(||jerk||^2 dt)` (only if path length L≥1 mm), alongside approach/closing speed. The normalized diagnostic controls algebraically for duration and path length but can be unstable for nearly static trajectories. Report missing/constant cases. Do not select a best jerk variant without showing all tested variants.

Compare each score with health loss *in the same phase*, and with final loss as a separately labelled retrospective association. Include duration in the speed/proximity/feedback baseline because phase durations differ. Use the same five-fold/seed protocol; compare core features on each phase's common eligible set. Phase-local regressions, 10 Hz and causal smoothing variants, and jerk-definition extensions are exploratory follow-ups informed by the trace audit. No advance-warning or causal inference from the recordings.

For the controlled campaign, analyze ramp, fixed one-second hold, and lift separately as well. The fixed hold window is important: it can contain damaging compression with almost no closing motion. Preserve saturation at zero health, report the unsaturated computed damage increments as a diagnostic only, and avoid interpreting zero further health loss after saturation as absence of loading.

## Follow-up checks and reporting

Because eight demonstrations already have zero health at closure, add positive-start-health and initially-undamaged subsets and include start health as a baseline covariate. Report these as exploratory saturation sensitivities, not replacements chosen by significance. Core controlled intervals use 2,000 whole-start bootstrap replicates, preserving all conditions from a sampled start. Save a common-eligible-sample comparison of raw and normalized jerk to check the normalization exclusion effect. The main report retains both favorable and unfavorable metric variants.
