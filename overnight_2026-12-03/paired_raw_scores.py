"""Paired whole-start intervals for the predeclared raw-score comparisons."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata
P=Path(__file__).resolve().parent
rows=[r for r in json.loads((P/'features.json').read_text())if r['phase']=='ramp_hold'and r['cohort']=='test'and r['campaign']=='primary']
def auc(y,x):
 if not y.any()or y.all():return None
 return float((rankdata(x)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
def run(rr):
 es=sorted({r['episode']for r in rr});groups=[np.flatnonzero([r['episode']==e for r in rr])for e in es];y=np.array([r['phase_loss']>=1 for r in rr]);xx={k:np.array([r[k]for r in rr])for k in ['gap_mean','jerk','command']};base={k:auc(y,x)for k,x in xx.items()};boot={k:[]for k in ['jerk','command']}
 for draw in np.random.default_rng(2831204).integers(len(es),size=(2000,len(es))):
  ix=np.concatenate([groups[i]for i in draw]);a={k:auc(y[ix],x[ix])for k,x in xx.items()}
  if a['gap_mean']is None:continue
  for k in boot:boot[k].append(a['gap_mean']-a[k])
 return {'n':len(rr),'n_starts':len(es),'positive':int(y.sum()),'auc':base,'gap_minus':{k:{'difference':None if base[k]is None else base['gap_mean']-base[k],'conditional_ci95':np.quantile(v,[.025,.975]).tolist()if v else None,'valid_bootstrap':len(v)}for k,v in boot.items()}}
result={'all':run(rows)}
for target in [.018,.020]:
 for rate in [.01,.04]:result[f't{target}_r{rate}']=run([r for r in rows if r['target']==target and r['rate']==rate])
(P/'raw_score_comparisons.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
