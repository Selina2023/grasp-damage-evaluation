"""Refit frozen models from compact features and verify primary published numbers.

Usage: python reproduce.py [--output outputs/reanalysis]
No simulator, source dataset, network, or test-label model selection is used.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'overnight_2026-12-03'


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reanalysis')
    args = parser.parse_args()
    out = args.output.resolve()
    if out == SOURCE.resolve() or SOURCE.resolve() in out.parents:
        parser.error('Output must not overwrite the archived campaign.')
    out.mkdir(parents=True, exist_ok=True)
    hashes = read(ROOT / 'provenance/artifact_hashes.json')
    for rel, expected in hashes.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    for name in ['protocol.json', 'manifest.json', 'FREEZE.json', 'features.json',
                 'geometry_audit.json', 'run_outcomes.json']:
        shutil.copyfile(SOURCE / name, out / name)
    spec = importlib.util.spec_from_file_location('campaign_analysis', SOURCE / 'analyze_campaign.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = out

    def feature_inputs():
        rows = read(out / 'features.json')
        meta = read(out / 'run_outcomes.json')
        manifest_ids = {r['run_id'] for r in read(out / 'manifest.json')['runs']}
        assert len(manifest_ids) == len(meta) == 928
        assert {r['run_id'] for r in meta} == manifest_ids
        assert len(rows) == 2784
        assert len({(r['run_id'], r['phase']) for r in rows}) == 2784
        train = [r for r in rows if r['phase'] == 'ramp_hold' and r['cohort'] == 'train']
        test = [r for r in rows if r['phase'] == 'ramp_hold' and r['cohort'] == 'test' and r['campaign'] == 'primary']
        assert len(train) == 480 and len(test) == 320
        assert len({r['episode'] for r in train}) == 24
        assert len({r['episode'] for r in test}) == 16
        assert not {r['episode'] for r in train} & {r['episode'] for r in test}
        return rows, read(out / 'geometry_audit.json'), meta

    # The historical wall-clock collection deadline is not a numerical parameter.
    # This adapter only replaces raw-trace extraction and that expired deadline.
    module.extract = feature_inputs
    module.checkpoint = lambda stage, detail=None: module.write(
        'analysis_progress.json', {'stage': stage, 'detail': detail, 'updated_utc': module.utc()})
    started = time.perf_counter()
    module.main()
    original = read(SOURCE / 'analysis.json')
    actual = read(out / 'analysis.json')
    maximum_error = 0.0
    checked = 0
    for scope in original['scopes']:
        for model, values in original['scopes'][scope]['models'].items():
            for metric in ['mae', 'logloss', 'auc', 'brier']:
                expected = values[metric]
                observed = actual['scopes'][scope]['models'][model][metric]
                if expected is None:
                    assert observed is None
                else:
                    delta = abs(observed - expected)
                    maximum_error = max(maximum_error, delta)
                    assert delta < 1e-7, (scope, model, metric, expected, observed)
                checked += 1
    # Also check paired intervals, calibration, cell results, and sensitivity outputs.
    all_numeric_checks = 0
    def compare(expected, observed, path='analysis'):
        nonlocal all_numeric_checks, maximum_error
        if isinstance(expected, dict):
            assert expected.keys() == observed.keys(), path
            for key in expected:
                if key not in ['created_utc', 'analysis_runtime_s']:
                    compare(expected[key], observed[key], path + '.' + key)
        elif isinstance(expected, list):
            assert len(expected) == len(observed), path
            for index, (left, right) in enumerate(zip(expected, observed)):
                compare(left, right, path + f'[{index}]')
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            delta = abs(expected - observed)
            assert delta < 1e-7, (path, expected, observed)
            maximum_error = max(maximum_error, delta)
            all_numeric_checks += 1
        else:
            assert expected == observed, path
    compare(original, actual)
    assert actual['outcomes'] == original['outcomes']
    assert actual['training_rows'] == 480
    for name in ['numeric_audit.py', 'gain_diagnostics.py', 'paired_raw_scores.py']:
        shutil.copyfile(SOURCE / name, out / name)
        subprocess.run([sys.executable, str(out / name)], check=True,
                       stdout=(out / (name + '.log')).open('w'))
    subprocess.run([sys.executable, str(ROOT / 'integrated_revision_2026-12-04/build.py')], check=True)
    result = {'status': 'pass', 'model_metric_comparisons': checked,
              'all_numeric_comparisons': all_numeric_checks,
              'maximum_absolute_error': maximum_error,
              'runtime_seconds': time.perf_counter() - started,
              'scope': 'Refit from checked compact features; raw physics not rerun.'}
    (out / 'REPRODUCTION_CHECK.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
