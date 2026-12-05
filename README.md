# Command context, gripper state, and simulated manipulation damage

This CS283 empirical study asks what trajectory measures establish about physical safety beyond task completion in a reduced Pick Egg simulation. It audits recorded phase coverage, compares raw arm jerk and gripper command discrepancy against command baselines, and tests whether measured gripper state improves held-out damage estimates under varied initial geometry. The final campaign contains 480 training executions from 24 parent recordings, 320 test executions from 16 other recordings, and 128 controller-gain perturbations. Outcomes are simulator-defined health loss, not observed fracture or human injury. This repository provides study code, compact derived numerical artifacts, frozen selections, and figure builders. It does not contain the manuscript, original demonstrations, images, external simulator assets, or trained model binaries.

## Quick reproduction: no simulator or downloads of research data

Python 3.12, a CPU, and approximately 500 MB for the Python environment are sufficient. The committed artifacts occupy about 10 MB. Run from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The command verifies archived artifact hashes, checks the 24/16 parent-recording split, refits all predeclared learners using training-only grouped cross-validation, reevaluates the 320 held-out and 128 gain-shift executions, rebuilds whole-parent bootstrap intervals, runs a numerical model audit, and builds four numerical paper figures. It compares 288 reported model/metric entries and all numeric fields in the paired intervals, calibration, per-condition results, and sensitivity analyses against the archived analysis with absolute tolerance `1e-7`. Outputs go to `outputs/reanalysis/` and `outputs/figures/`; archived results remain untouched. Expect roughly 1–3 minutes on a recent Apple Silicon laptop. Cross-platform linear algebra differences may affect the last digits. The figure builder uses Arial when installed and falls back to Matplotlib's bundled DejaVu Sans.

`outputs/reanalysis/REPRODUCTION_CHECK.json` is written only after all checks pass. This verifies analysis from compact derived features. It does **not** independently recreate those features from raw simulation. Full raw-trace integrity checks were performed for the original campaign and are archived in `overnight_2026-12-03/validation.json`.

## Main findings and their limits

- On the new 320-execution test cohort, raw arm jerk had AUC 0.515, raw gripper discrepancy 0.732, and command tightness 0.924 for closure/hold loss of at least one health point.
- For the predeclared tree learner, adding measured gripper state to commands reduced severity MAE from 6.229 to 5.171 health points. The paired reduction was 1.059, with a 95% interval of [0.282, 2.004] from resampling 16 whole parent recordings. Matched arm-feature and initial-alignment comparisons are in `analysis.json`.
- State information was useful within the tested controller setting. Under controller-gain changes, the fixed predictor degraded and discrepancy decreased while loading increased. This is not a universal damage score, an early-warning validation, or evidence about human injury.
- All 320 main test executions met the study lift criterion; 223 accumulated at least one point of full-run loss. Closure/hold loss and full-run loss are distinct outcomes.

Models use complete closure/hold summaries, including observations after damage begins. No prospective prediction claim is made. Confidence intervals condition on fitted models, include all variants of a parent recording together, and do not adjust for multiple comparisons or retraining uncertainty. Assigned offsets undergo settling, so achieved offsets differ. The reduced scene omits unavailable geometry and does not reproduce the full benchmark environment.

## Repository and result map

Paths intentionally preserve the original study's layout below its `final_project` directory.

| Paper component | Inputs / archived result | Executable source |
|---|---|---|
| Recorded data audit and phase coverage | `results/episode_checks.json`, `results/main_study/phase_*.json` | `scripts/verify_data.py`, `scripts/phase_analysis.py` (raw data required) |
| 168-execution exploratory study | `results/main_study/controlled_*.json`, selection | `scripts/controlled_study.py`, `scripts/analyze_controlled.py` |
| Gripper/loading feature analysis | `results/gripper_loading/` | `scripts/gripper_loading_analysis.py` |
| Frozen 96-execution validation | `results/validation_study/analysis.json`, features, selection | `scripts/validation_study.py`, `scripts/analyze_validation.py` |
| Posthoc command/arm/gripper ablation | `review/additional/command_state_ablation.json` | `review/additional/command_state_ablation.py` |
| 800-execution geometry campaign + 128 gain runs | `overnight_2026-12-03/protocol.json`, `manifest.json`, `FREEZE.json` | `overnight_2026-12-03/run_campaign.py` (historical runner), `rerun_campaign.py` (new output adapter) |
| Held-out performance table, intervals, calibration | `overnight_2026-12-03/analysis.json`, `predictions.json`, `training_cv.json` | `reproduce.py` calls unchanged `overnight_2026-12-03/analyze_campaign.py` |
| Gain response and paired differences | `gain_diagnostics.json`, `raw_score_comparisons.json` in that directory | `gain_diagnostics.py`, `paired_raw_scores.py` |
| Coverage, ranking, paired trace, gain response figures | Derived artifacts above; two own-simulator counterexample traces included | `integrated_revision_2026-12-04/build.py` |
| Task montage | Recorded `demo_0`, frames 75, 155, 181; metadata included | `integrated_revision_2026-12-04/render_task.py`, then `build.py`; raw data/assets required |
| Benchmark comparison / decision memo | Literature review and interpretation | No numerical generator; see manuscript references |

`RESULTS.txt` and `CLAIM_VERDICT.txt` document the completed new campaign. `provenance/packaging_sources.json` records hashes of original source files before packaging. Only output routing, optional montage handling, and font portability were changed in the packaged figure builders. The historical runner, protocol, manifest, and analysis source remain byte-identical. `reproduce.py` replaces the expired collection deadline and raw-trace extraction at runtime, using checked archived features, without changing model or evaluation logic.

## Full simulation and recorded-data reproduction (optional)

The compact path above is the tested submission entry point. To regenerate raw physics, obtain the external sources listed in `DATA_AND_LICENSES.md` and use the preparation utility:

```bash
python -m pip install -r requirements-simulator.txt
python prepare_external.py --download
python rerun_campaign.py --output outputs/physics --max-runs 2 --hours 1
# After checking the two-run smoke test, use a new output directory for all 928:
python rerun_campaign.py --output outputs/full-physics --hours 2
```

`prepare_external.py` downloads pinned external archives and demonstrations with SHA-256 verification; inspect the upstream terms before downloading. Downloads require approximately 2.5 GB, with additional extracted storage. This repository does not grant rights to external data. No paid resources or GPU are required. Original collection took about 40 minutes wall time including host suspension; individual executions typically took 1–2 seconds. Full collection is resumable and reports failures rather than replacing starts. The new output protocol changes only the wall-clock deadline. Full regeneration may vary across platform/compiler/MuJoCo versions and was not repeated merely to package the submission.

After a complete regeneration, `rerun_campaign.py --analyze-existing outputs/full-physics` extracts features from every raw run and uses the same analysis. For raw recorded analyses, run `python scripts/verify_data.py` and then `python scripts/phase_analysis.py`; these scripts write their historical `results/` locations, so use a separate checkout if retaining archived results. The 168- and 96-execution runners likewise target their historical result directories. Do not combine newly generated and archived traces without checking provenance.

Optional task montage after installing simulator dependencies and obtaining data/assets:

```bash
python integrated_revision_2026-12-04/render_task.py
python integrated_revision_2026-12-04/build.py
```

Headless rendering requires a supported MuJoCo OpenGL backend; numerical analyses do not. Images show recorded simulated poses and stored health annotations, not visible fracture. The numerical figure builder skips the montage when those externally derived images are unavailable.

## Fixed analysis choices

The predeclared protocol contains all features and comparisons. `GRIP` comprises minimum aperture, mean positive aperture discrepancy, its time integral, and closing speed. Commands are target and closure rate. Arm/context features, assigned offsets, and measured initial relative position have separate matched comparisons. Privileged loading is a diagnostic, never an input to the candidate damage models. ExtraTrees uses 256 trees and training-only six-fold `GroupKFold` to select leaf size from `[1,4,12]`, separately for severity and classification. Ridge alpha is 1; logistic C is 1; standardization is fit on training data only. Random seed is 2831204. Each of 2000 bootstrap draws samples whole parent recordings. Older exploratory analyses use their documented seeds and remain labeled exploratory.

## Access and licensing

The submission repository is private. A URL alone does not give course staff access; the owner must grant the intended reviewers access or choose a different visibility before submission. No invitations are sent by this code. Study code has not been assigned an open-source license. External dependency licenses and dataset licensing gaps are documented in `DATA_AND_LICENSES.md`; upstream assets and demonstrations are not redistributed.

## Validation record

`provenance/RELEASE_CHECK.json` records the remote-checkout analysis check and a two-execution physics smoke test. The smoke test reused previously downloaded, checksum-pinned external inputs; it is not a claim that the multi-gigabyte download path or all 928 physics runs were rerun during packaging. On the tested host, NumPy/BLAS emitted matrix-product warnings in some linear-model operations. The numerical audit independently checks finite coefficients and predictions against explicit contractions and a separate Ridge least-squares solution. The reported refit matched archived metrics exactly; failures of these checks should be investigated rather than ignored.
