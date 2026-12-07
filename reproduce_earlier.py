"""Regenerate the recorded-data, 168-run, and 96-run studies in an isolated directory."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STEPS = [
    'verify_data.py', 'recorded_analysis.py', 'phase_analysis.py',
    'controlled_study.py', 'analyze_controlled.py',
    'gripper_loading_analysis.py', 'validation_study.py', 'analyze_validation.py',
    'normalization_common_sample.py',
    'validate_main_study.py', 'validate_gripper_loading.py',
    'validate_validation_study.py', 'damage_decomposition.py',
    'reconstruct_success.py', 'reconstruction_audit.py', 'saturation_sensitivity.py',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/earlier')
    args = parser.parse_args()
    out = args.output.resolve()
    if not __debug__:
        parser.error('Run without -O: verification requires Python assertions.')
    base = (ROOT / 'outputs').resolve()
    if out == base or not out.is_relative_to(base):
        parser.error('Choose a new subdirectory of outputs/.')
    if out.exists() and any(out.iterdir()):
        parser.error('Use an empty output directory; earlier scripts do not support resuming.')
    for name in ['data', 'vendor']:
        if not (ROOT / name).is_dir():
            parser.error('Run prepare_external.py --download first.')
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / 'scripts', out / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['MAIN_STUDY_PROTOCOL.md', 'VALIDATION_PROTOCOL.md', 'ANALYSIS_AMENDMENT.md']:
        shutil.copyfile(ROOT / name, out / name)
    for name in ['data', 'vendor']:
        (out / name).symlink_to(ROOT / name, target_is_directory=True)
    (out / 'results/main_study').mkdir(parents=True)
    (out / 'logs').mkdir()
    started = time.perf_counter()
    for step in STEPS:
        print('Running', step, flush=True)
        with (out / 'logs' / (step + '.log')).open('w') as log:
            subprocess.run([sys.executable, str(out / 'scripts' / step)],
                           cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    ablation = out / 'review/additional'
    ablation.mkdir(parents=True)
    shutil.copyfile(ROOT / 'review/additional/command_state_ablation.py',
                    ablation / 'command_state_ablation.py')
    with (out / 'logs/command_state_ablation.py.log').open('w') as log:
        subprocess.run([sys.executable, str(ablation / 'command_state_ablation.py')],
                       cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'compare_reproduction.py'), 'earlier', str(out)], check=True)
    result = {'status': 'pass', 'steps': STEPS, 'runtime_seconds': time.perf_counter() - started,
              'scope': 'Recorded-data analysis, 264 simulator executions, integrity checks, and archive comparison.'}
    (out / 'RUN_CHECK.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
