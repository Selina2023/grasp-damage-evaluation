# Assessing object damage in robotic grasping

Code and results for a study of trajectory measurements in the simulated Pick Egg task. We compare arm jerk and gripper-state measurements with simulator-defined object damage, test what observations add beyond grasp commands, and change actuator gain to test the limits of the learned relationship.

The study includes 60 recorded demonstrations, 168 exploratory grasps, 96 validation grasps, and a matched prediction experiment with 480 training, 320 test, and 128 gain-shift executions. Gripper features reduce test severity MAE from 6.229 to 5.171 health points with matched ExtraTrees models. The predictor loses accuracy under actuator-gain changes. Health loss is a simulator annotation; these experiments do not measure physical fracture or validate damage prevention.

## Reproduce the analysis

Requires Python 3.12 and a CPU. No simulator, research-data download, or GPU is needed for this path.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

This refits the models from the included trajectory features, checks the training/test split, recomputes paired confidence intervals, checks numerical stability, and compares results with the archived analysis. It checks 288 model/metric entries and 6,462 numeric fields at absolute tolerance `1e-7`. Four numerical figures are rebuilt from the archived study results. Outputs are written to `outputs/reanalysis/` and `outputs/figures/`.

A run that matches the archived values within tolerance writes `outputs/reanalysis/REPRODUCTION_CHECK.json` with `status: pass`. The reference analysis was verified on macOS arm64. Other platforms may produce different fitted trees even with pinned packages and fixed seeds. To finish diagnostics and inspect those differences, run `python reproduce.py --report-platform-differences`. A nonmatching run is labeled `completed_with_differences`, with every discrepancy in `ANALYSIS_COMPARISON.json`; it is not an archive-reproduction pass. Linux CI checks execution and records this distinction. This path verifies the analysis, not the derivation of features from raw simulation. Allow several minutes and roughly 500 MB for the environment. The [validation report](provenance/RELEASE_CHECK.json) records the tested environment and runtimes. A fresh macOS arm64 run regenerated all 1,192 planned simulator executions: the 928-run campaign matched 136,829 archived numeric fields exactly, and the 264 earlier executions passed 65,245 comparisons with the preliminary float32 tolerances described below.

## Regenerate simulator executions

Read [data sources and licenses](DATA_AND_LICENSES.md), then run:

```bash
python -m pip install -r requirements-simulator.txt
python prepare_external.py --download
python rerun_campaign.py --output outputs/smoke --max-runs 2
python rerun_campaign.py --output outputs/physics --hours 2
python rerun_campaign.py --analyze-existing outputs/physics
python compare_reproduction.py campaign outputs/physics
```

The downloader verifies pinned archive and dataset hashes before extraction. It requires about 2.5 GB of downloads plus space for extracted assets and new traces. Numerical simulation runs on a CPU. All 928 conditions must finish without failures before analysis. Reuse the same output directory to resume an interrupted collection; failed conditions are not replaced. Physics may differ across platforms or dependency versions.

The original wall-clock deadline is replaced for regeneration. Experimental conditions and archived results remain unchanged. The original runner, analysis, manifest, and protocol are retained in `overnight_2026-12-03/`; use the root-level wrappers rather than invoking the historical deadline-bound scripts directly.

## Earlier experiments and recorded data

The original protocols are included as `MAIN_STUDY_PROTOCOL.md`, `ANALYSIS_AMENDMENT.md`, and `VALIDATION_PROTOCOL.md`. After preparing external inputs, run:

```bash
python reproduce_earlier.py --output outputs/earlier
```

This runs the recorded-data audit and temporal analysis, regenerates the 168 exploratory and 96 validation executions, and repeats the sensitivity analyses and post-hoc ablation. Independent integrity checks and comparisons with archived outputs must pass. It copies the historical scripts into a new output directory so their original output paths cannot overwrite archived results. Logs are written under `outputs/earlier/logs/`. Unlike the matched campaign, these older runners do not support resuming; choose a fresh output directory for each run. Comparisons use absolute tolerance `1e-7`, except the preliminary float32 episode audit (`1e-5`) and its correlations (`1e-6`). The report records errors and tolerances per file; all downstream analyses retain the tighter bound.

## Figures and results

| Result | Archived data | Code |
|---|---|---|
| Recorded damage and temporal coverage | `results/episode_checks.json`, `results/main_study/phase_analysis.json` | `scripts/verify_data.py`, `scripts/phase_analysis.py` |
| Exploratory grasp outcomes | `results/main_study/controlled_analysis.json` | `scripts/controlled_study.py`, `scripts/analyze_controlled.py` |
| Gripper/loading comparisons | `results/gripper_loading/` | `scripts/gripper_loading_analysis.py` |
| Validation AUC and command-specific results | `results/validation_study/analysis.json` | `scripts/validation_study.py`, `scripts/analyze_validation.py` |
| Post-hoc feature ablation | `review/additional/command_state_ablation.json` | `review/additional/command_state_ablation.py` |
| Matched prediction and gain results | `overnight_2026-12-03/analysis.json` | `reproduce.py` or `rerun_campaign.py` |
| All numerical figures | Sources above and two included simulator traces | `integrated_revision_2026-12-04/build.py` |

Optional task images require external data/assets and a working MuJoCo OpenGL backend:

```bash
python integrated_revision_2026-12-04/render_task.py
python integrated_revision_2026-12-04/build.py
```

Recorded poses are rendered at fixed frames; images do not depict physical fracture. The figure builder skips the montage when rendered images are absent. Fonts fall back to DejaVu Sans if Arial is unavailable.

## Interpretation and reproducibility details

- Damage means at least one health point lost. The primary prediction interval is closure plus hold; full-execution damage is reported separately.
- Features include observations after damage begins. Results concern retrospective assessment, not early warning.
- ExtraTrees uses 256 trees, seed 2831204, and six-fold cross-validation grouped by starting state (explicit reference assignments in `provenance/training_folds.json`) to select minimum leaf size from `[1, 4, 12]`. Selection uses training outcomes only. The command-only and augmented models share the search space and folds.
- Confidence intervals resample whole starting states in 2,000 paired draws. They condition on fitted models and exclude retraining uncertainty. The primary test set has 16 starting states, not 320 independent starts.
- Gripper features are minimum aperture, mean positive command discrepancy, integrated discrepancy, and closing speed. Loading signals contribute to the simulated damage formula and are excluded from candidate predictors.
- The reconstructed scene omits unavailable collision geometry. Assigned object offsets can change during settling. This is not a reproduction of the complete benchmark environment.

Exact feature definitions, selections, seeds, and archived checks are in the protocols and JSON files. Frozen protocols retain their original dated scope notes. The manually reviewed trace annotations are archival records, not generated analysis outputs. `provenance/artifact_hashes.json` protects the archived numerical evidence. `provenance/packaging_sources.json` records the original packaging sources. The current verification scope is recorded separately in `provenance/RELEASE_CHECK.json`.

## Data and licensing

The repository includes study code, derived numerical data, and two simulator-generated traces. It excludes original demonstrations, rendered images, external code/assets, and model binaries. External inputs retain their upstream terms; see [DATA_AND_LICENSES.md](DATA_AND_LICENSES.md). No open-source license has been granted for the study code. Repository visibility does not grant rights to redistribute external data.
