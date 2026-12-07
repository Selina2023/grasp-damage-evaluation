"""Preserve the reference training folds across NumPy sorting implementations."""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent


def validation_starts():
    return json.loads((ROOT / 'provenance/training_folds.json').read_text())['validation_starts_by_fold']


class ReferenceGroupKFold:
    def __init__(self, n_splits=6):
        self.folds = validation_starts()
        if n_splits != len(self.folds):
            raise ValueError('The archived study uses six fixed folds.')

    def split(self, X, y=None, groups=None):
        groups = np.asarray(groups)
        expected = [start for fold in self.folds for start in fold]
        if len(expected) != len(set(expected)) or set(groups) != set(expected):
            raise ValueError('Training starts do not match the reference folds.')
        if len(X) != len(groups):
            raise ValueError('Features and groups have different lengths.')
        for starts in self.folds:
            mask = np.isin(groups, starts)
            yield np.flatnonzero(~mask), np.flatnonzero(mask)


def install_reference_folds(module, output):
    rows = json.loads((ROOT / 'overnight_2026-12-03/features.json').read_text())
    groups = np.array([r['episode'] for r in rows if r['phase'] == 'ramp_hold' and r['cohort'] == 'train'])
    native = [sorted(set(groups[validation])) for _, validation in
              GroupKFold(6).split(np.zeros(len(groups)), groups=groups)]
    frozen = validation_starts()
    report = {'used': 'explicit reference folds', 'native_matches_reference': native == frozen,
              'reference_validation_starts': frozen, 'native_validation_starts': native}
    (output / 'FOLD_CHECK.json').write_text(json.dumps(report, indent=2) + '\n')
    module.GroupKFold = ReferenceGroupKFold
