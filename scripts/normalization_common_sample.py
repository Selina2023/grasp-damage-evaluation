"""Compare jerk definitions on the same eligible successful exploratory grasps.

Scores use ramp-plus-hold motion; the outcome is full-execution health loss.
This reproduces the archived retrospective sensitivity check, not early warning.
"""
import json
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / 'results/main_study'
rows = json.loads((OUT / 'controlled_features.json').read_text())
keys = ['jerk', 'jerk_dimensionless']
rows = [row for row in rows if row['lift_success']
        and all(row['ramp_hold'][key] is not None for key in keys)]
loss = [row['loss'] for row in rows]
result = {'n_common': len(rows), 'scores': {}}
for key in keys:
    score = [row['ramp_hold'][key] for row in rows]
    result['scores'][key] = {
        'auc': float(roc_auc_score([value >= 1 for value in loss], score)),
        'rho': float(spearmanr(loss, score).statistic),
    }
(OUT / 'normalization_common_sample.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
