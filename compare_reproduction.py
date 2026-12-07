"""Compare regenerated study outputs with the archived numerical evidence."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Wall-clock metadata changes on every execution. The campaign wrapper changes
# protocol/manifest hashes only to replace the expired collection deadline.
TIMING = {'created_utc', 'started_utc', 'updated_utc', 'runtime_s', 'analysis_runtime_s'}
# Preliminary audit percentiles retain float32 arrays. Their interpolation
# differs by up to 8.6e-6 from the archive under the pinned NumPy version.
# All downstream analysis and simulator comparisons retain the tighter bound.
LEGACY_FLOAT32_TOLERANCES = {'episode_checks.json': 1e-5, 'data_verification.json': 1e-6}
CAMPAIGN_FILES = ['features.json', 'geometry_audit.json', 'run_outcomes.json',
                  'training_cv.json', 'predictions.json', 'analysis.json',
                  'numeric_audit.json', 'gain_diagnostics.json', 'raw_score_comparisons.json']
EARLIER_FILES = [
    'data_manifest.json', 'data_verification.json', 'episode_checks.json', 'damage_decomposition.json',
    'main_study/normalization_common_sample.json',
    'reconstructed_success.json', 'reconstruction_audit.json',
    'main_study/validation.json', 'gripper_loading/validation.json',
    'validation_study/validation.json', 'main_study/saturation_sensitivity.json',
    'main_study/recorded_features.json', 'main_study/recorded_analysis.json',
    'main_study/oof_predictions.json', 'main_study/recorded_exclusions.json',
    'main_study/phase_features.json', 'main_study/phase_boundaries.json',
    'main_study/phase_exclusions.json', 'main_study/phase_analysis.json',
    'main_study/selection.json', 'main_study/controlled_summary.json',
    'main_study/controlled_features.json', 'main_study/controlled_analysis.json',
    'gripper_loading/features.json', 'gripper_loading/analysis.json',
    'gripper_loading/predictions.json', 'gripper_loading/within_moderate.json',
    'validation_study/selection.json', 'validation_study/controlled_summary.json',
    'validation_study/features.json', 'validation_study/analysis.json',
    'validation_study/severity_predictions.json',
    'validation_study/demo_28_t0.018_r0.040.json',
    'validation_study/demo_58_t0.018_r0.040.json',
]


def compare(expected, actual, path, ignored, stats, tolerance=1e-7):
    if type(expected) is not type(actual) and not (
            type(expected) in (int, float) and type(actual) in (int, float)):
        raise ValueError(f'{path}: different value types')
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f'{path}: different fields')
        for key in expected:
            if key not in ignored:
                compare(expected[key], actual[key], f'{path}.{key}', ignored, stats, tolerance)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(f'{path}: different lengths')
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f'{path}[{i}]', ignored, stats, tolerance)
    elif type(expected) in (int, float):
        if not math.isfinite(expected) or not math.isfinite(actual):
            raise ValueError(f'{path}: non-finite value')
        error = abs(expected - actual)
        if error > tolerance:
            raise ValueError(f'{path}: expected {expected}, observed {actual}')
        stats['numeric_fields'] += 1
        stats['maximum_absolute_error'] = max(stats['maximum_absolute_error'], error)
    elif expected != actual:
        raise ValueError(f'{path}: expected {expected!r}, observed {actual!r}')


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['campaign', 'earlier'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    base = (ROOT / 'outputs').resolve()
    if output == base or not output.is_relative_to(base):
        parser.error('Choose a completed reproduction directory within outputs/.')
    marker = output / 'ARCHIVE_COMPARISON.json'
    marker.unlink(missing_ok=True)
    ignored = set(TIMING)
    if args.kind == 'campaign':
        archived = ROOT / 'overnight_2026-12-03'
        actual = output
        files = CAMPAIGN_FILES
        # Verify the changed hashes refer to the same scientific protocol.
        original_protocol = read(archived / 'protocol.json')
        rerun_protocol = read(output / 'protocol.json')
        original_protocol.pop('hard_deadline_utc')
        rerun_protocol.pop('hard_deadline_utc')
        if original_protocol != rerun_protocol:
            raise ValueError('Scientific protocol changed')
        if read(archived / 'manifest.json')['runs'] != read(output / 'manifest.json')['runs']:
            raise ValueError('Planned conditions changed')
        ignored |= {'protocol_sha256', 'manifest_sha256'}
    else:
        archived = ROOT / 'results'
        actual = output / 'results'
        files = EARLIER_FILES
    stats = {'status': 'pass', 'files': len(files), 'numeric_fields': 0,
             'maximum_absolute_error': 0., 'default_absolute_tolerance': 1e-7,
             'ignored_metadata_fields': sorted(ignored)}
    stats['per_file'] = {}
    for name in files:
        tolerance = LEGACY_FLOAT32_TOLERANCES.get(name, 1e-7) if args.kind == 'earlier' else 1e-7
        file_stats = {'numeric_fields': 0, 'maximum_absolute_error': 0., 'absolute_tolerance': tolerance}
        compare(read(archived / name), read(actual / name), name, ignored, file_stats, tolerance)
        stats['per_file'][name] = file_stats
        stats['numeric_fields'] += file_stats['numeric_fields']
        stats['maximum_absolute_error'] = max(stats['maximum_absolute_error'], file_stats['maximum_absolute_error'])
    if args.kind == 'earlier':
        for name in ['command_state_ablation.json', 'ablation_predictions.json']:
            compare(read(ROOT / 'review/additional' / name),
                    read(output / 'review/additional' / name),
                    name, ignored, stats)
            stats['files'] += 1
    marker.write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
