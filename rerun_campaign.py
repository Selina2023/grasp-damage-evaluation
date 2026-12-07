"""Regenerate frozen experiment conditions into a new, resumable output directory."""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from reproduce import run_diagnostics
from reference_folds import install_reference_folds

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'overnight_2026-12-03'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location('campaign', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/physics')
    parser.add_argument('--hours', type=float, default=2.)
    parser.add_argument('--max-runs', type=int)
    parser.add_argument('--analyze-existing', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O: verification requires Python assertions.')
    if args.hours <= 0 or (args.max_runs is not None and args.max_runs <= 0):
        parser.error('hours and max-runs must be positive')
    out = (args.analyze_existing or args.output).resolve()
    if out == (ROOT / 'outputs').resolve() or not out.is_relative_to((ROOT / 'outputs').resolve()):
        parser.error('Use a new directory inside outputs/ to protect archived study data.')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ARCHIVE_COMPARISON.json').unlink(missing_ok=True)
    (out / 'validation.json').unlink(missing_ok=True)
    if args.analyze_existing:
        if not (out / 'summary.json').exists():
            parser.error('No completed run summary found')
        summary = json.loads((out / 'summary.json').read_text())
        if summary['completed'] != 928 or summary['failures']:
            parser.error('Analysis requires all 928 planned runs and zero failures')
        module = load(SOURCE / 'analyze_campaign.py'); module.HERE = out
        install_reference_folds(module, out)
        module.checkpoint = lambda stage, detail=None: module.write(
            'analysis_progress.json', {'stage': stage, 'detail': detail, 'updated_utc': module.utc()})
        module.main()
        validator = load(SOURCE / 'validate_campaign.py')
        validator.P = out
        validator.main()
        run_diagnostics(out)
        return
    for file in ['data/pick_egg_all.hdf5', 'vendor/ARISE-Initiative-robosuite-aaa8b9b/robosuite/__init__.py']:
        if not (ROOT / file).exists():
            parser.error('Missing external inputs. Run prepare_external.py --download first.')
    # New deadline is an execution convenience; all experimental conditions remain fixed.
    protocol = json.loads((SOURCE / 'protocol.json').read_text())
    if (out / 'protocol.json').exists():
        previous = json.loads((out / 'protocol.json').read_text())
        strip_deadline = lambda p: {k: v for k, v in p.items() if k != 'hard_deadline_utc'}
        if strip_deadline(previous) != strip_deadline(protocol):
            parser.error('Existing output has different experimental settings; use a new directory.')
        previous_manifest = json.loads((out / 'manifest.json').read_text())
        original_manifest = json.loads((SOURCE / 'manifest.json').read_text())
        if previous_manifest['runs'] != original_manifest['runs']:
            parser.error('Existing output has different planned runs; use a new directory.')
        if digest(out / 'run_campaign.py') != digest(SOURCE / 'run_campaign.py'):
            parser.error('Existing output used different simulator code; use a new directory.')
    elif any(out.iterdir()):
        parser.error('Output directory is not an empty or resumable campaign directory.')
    protocol['hard_deadline_utc'] = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=args.hours)).isoformat()
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    manifest = json.loads((SOURCE / 'manifest.json').read_text())
    manifest['protocol_sha256'] = digest(out / 'protocol.json')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copyfile(SOURCE / 'run_campaign.py', out / 'run_campaign.py')
    freeze = {'protocol_sha256': digest(out / 'protocol.json'), 'manifest_sha256': digest(out / 'manifest.json'),
              'runner_sha256': digest(out / 'run_campaign.py'), 'source_frozen_manifest_sha256': digest(SOURCE / 'manifest.json'),
              'scope': 'Regeneration with new wall-clock deadline; original experiment conditions unchanged.'}
    (out / 'FREEZE.json').write_text(json.dumps(freeze, indent=2) + '\n')
    module = load(SOURCE / 'run_campaign.py'); module.HERE = out
    sys.argv = [str(SOURCE / 'run_campaign.py')]
    if args.max_runs:
        sys.argv += ['--max-runs', str(args.max_runs)]
    module.main()
    summary = json.loads((out / 'summary.json').read_text())
    expected = args.max_runs or 928
    if summary['completed'] != expected or summary['failures']:
        raise RuntimeError('Incomplete campaign: inspect summary.json; no failed starts are replaced.')


if __name__ == '__main__':
    main()
