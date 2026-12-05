import json,hashlib,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'results/validation_study';s=json.loads((P/'selection.json').read_text());a=json.loads((P/'analysis.json').read_text());rr=json.loads((P/'controlled_summary.json').read_text())['runs'];assert len(rr)==96
for e,k,fb in s['selected']:
 runs=[r for r in rr if r['episode']==e];assert len(runs)==8
 traces=[json.loads((P/f"{r['episode']}_{r['condition']}.json").read_text()) for r in runs]
 for d in traces:
  assert np.allclose(d['initial_egg'],traces[0]['initial_egg'],atol=1e-12,rtol=0);assert np.allclose(d['initial_eef'],traces[0]['initial_eef'],atol=1e-12,rtol=0)
  h=100
  for t in d['trace']:
   assert np.isfinite(t['eef_pos']+t['egg_pos']+[t['health'],t['qs'],t['impact'],t['aperture']]).all();expected=max(0,h-float(np.clip(10*t['impact']+t['qs']-15,0,100)));assert abs(t['health']-expected)<1e-8;h=t['health']
assert sum(x[2] for x in s['selected'])==6
assert hashlib.sha256((R/'VALIDATION_PROTOCOL.md').read_bytes()).hexdigest()==a['protocol_hash']
f=[x for x in json.loads((P/'features.json').read_text()) if x['phase']=='ramp_hold'];errors=[]
for key in ['jerk','gap_mean','command','qs_peak']:
 pos=[r[key] for r in f if r['phase_loss']>=1];neg=[r[key] for r in f if r['phase_loss']<1];manual=np.mean([float(p>n)+.5*float(p==n) for p in pos for n in neg]);errors.append(abs(manual-a['ranking']['all']['auc'][key]))
assert max(errors)<1e-12
out={'runs':96,'starts':12,'feedback_groups':[6,6],'matched_initial_geometry':True,'finite_traces':True,'health_accounting':True,'protocol_hash_unchanged':True,'independent_pairwise_auc_error':max(errors),'no_old_controlled_starts':a['prior_controlled_start_overlap']==0};(P/'validation.json').write_text(json.dumps(out,indent=2));print(out)
