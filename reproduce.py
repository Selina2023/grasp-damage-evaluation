"""Refit frozen models from compact features and verify primary published numbers.

Usage: python reproduce.py [--output outputs/reanalysis]
No simulator, source dataset, network, or test-label model selection is used.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from reference_folds import install_reference_folds

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'overnight_2026-12-03'


def read(path):
    return json.loads(path.read_text())


def run_diagnostics(out):
    for name in ['numeric_audit.py', 'gain_diagnostics.py', 'paired_raw_scores.py']:
        shutil.copyfile(SOURCE / name, out / name)
        with (out / (name + '.log')).open('w') as log:
            subprocess.run([sys.executable, str(out / name)], check=True, stdout=log)


def compare_analysis(original, actual):
    """Record numerical differences; never relax schema or finiteness checks."""
    differences = []
    stats = {'numeric_fields': 0, 'maximum_absolute_error': 0.}

    def compare(expected, observed, path='analysis'):
        if isinstance(expected, dict):
            assert isinstance(observed, dict) and expected.keys() == observed.keys(), path
            for key in expected:
                if key not in ['created_utc', 'analysis_runtime_s']:
                    compare(expected[key], observed[key], path + '.' + key)
        elif isinstance(expected, list):
            assert isinstance(observed, list) and len(expected) == len(observed), path
            for index, (left, right) in enumerate(zip(expected, observed)):
                compare(left, right, path + f'[{index}]')
        elif '.calibration_bins[' in path and (expected is None or observed is None):
            if expected != observed:
                value = observed if expected is None else expected
                assert type(value) in (int, float) and math.isfinite(value), path
                differences.append({'path': path, 'expected': expected, 'observed': observed})
        elif type(expected) in (int, float):
            assert type(observed) in (int, float) and math.isfinite(observed), path
            error = abs(expected - observed)
            stats['numeric_fields'] += 1
            stats['maximum_absolute_error'] = max(stats['maximum_absolute_error'], error)
            if error >= 1e-7:
                differences.append({'path': path, 'expected': expected, 'observed': observed,
                                    'absolute_error': error})
        else:
            assert expected == observed, path

    compare(original, actual)
    return dict(stats, absolute_tolerance=1e-7, archive_match=not differences,
                difference_count=len(differences), differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/reanalysis')
    parser.add_argument('--report-platform-differences', action='store_true',
                        help='Complete diagnostics and record differences without claiming archive equality.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O: verification requires Python assertions.')
    out = args.output.resolve()
    output_root = (ROOT / 'outputs').resolve()
    if out == output_root or not out.is_relative_to(output_root):
        parser.error('Choose a subdirectory of outputs/ to protect archived inputs.')
    out.mkdir(parents=True, exist_ok=True)
    # A failed rerun must not leave a previous success marker behind.
    (out / 'REPRODUCTION_CHECK.json').unlink(missing_ok=True)
    (out / 'ANALYSIS_COMPARISON.json').unlink(missing_ok=True)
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
    install_reference_folds(module, out)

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
    # Replace raw-trace extraction and the expired deadline; reference folds are explicit.
    module.extract = feature_inputs
    module.checkpoint = lambda stage, detail=None: module.write(
        'analysis_progress.json', {'stage': stage, 'detail': detail, 'updated_utc': module.utc()})
    started = time.perf_counter()
    module.main()
    original = read(SOURCE / 'analysis.json')
    actual = read(out / 'analysis.json')
    comparison = compare_analysis(original, actual)
    (out / 'ANALYSIS_COMPARISON.json').write_text(json.dumps(comparison, indent=2) + '\n')
    checked = sum(len(scope['models']) * 4 for scope in original['scopes'].values())
    assert actual['outcomes'] == original['outcomes']
    assert actual['training_rows'] == 480
    run_diagnostics(out)
    subprocess.run([sys.executable, str(ROOT / 'integrated_revision_2026-12-04/build.py')], check=True)
    if not comparison['archive_match'] and not args.report_platform_differences:
        raise RuntimeError('Archive comparison failed; inspect ANALYSIS_COMPARISON.json. '
                           'Use --report-platform-differences to complete an explicitly nonmatching run.')
    result = {'status': 'pass' if comparison['archive_match'] else 'completed_with_differences',
              'archive_comparison_passed': comparison['archive_match'],
              'model_metric_comparisons': checked,
              'all_numeric_comparisons': comparison['numeric_fields'],
              'maximum_absolute_error': comparison['maximum_absolute_error'],
              'difference_count': comparison['difference_count'],
              'runtime_seconds': time.perf_counter() - started,
              'scope': 'Refit from checked compact features; raw physics not rerun.'}
    (out / 'REPRODUCTION_CHECK.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
