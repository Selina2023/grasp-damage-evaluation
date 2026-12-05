from pathlib import Path
import json,hashlib,numpy as np
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'results/main_study';selection=json.loads((O/'selection.json').read_text());rows=json.loads((O/'controlled_summary.json').read_text())['runs']
assert len(rows)==168 and len({(r['episode'],r['condition']) for r in rows})==168
assert len(set(r['episode'] for r in rows))==24
assert hashlib.sha256((ROOT/'MAIN_STUDY_PROTOCOL.md').read_bytes()).hexdigest()==selection['protocol_sha256']
for name,k,fb in selection['selected']:
 rr=[r for r in rows if r['episode']==name];assert len(rr)==7;assert len({tuple(r['initial_egg']) for r in rr})==1;assert len({tuple(r['initial_eef']) for r in rr})==1
 for r in rr:
  d=json.loads((O/f"{name}_{r['condition']}.json").read_text());t=d['trace'];assert d['finite'];assert all(np.isfinite(v['eef_pos']).all() and np.isfinite(v['egg_pos']).all() for v in t)
  assert all(t[i]['health']<=t[i-1]['health']+1e-10 for i in range(1,len(t)))
  assert sum(v['phase']=='hold' for v in t)==20;assert sum(v['phase']=='lift' for v in t)==40
  assert abs(t[-1]['finger_target']-r['target'])<1e-10
  assert abs(sum(v['loss_increment'] for v in t)-r['loss'])<1e-7
bounds=json.loads((O/'phase_boundaries.json').read_text());assert len(bounds)==60
for r in bounds:assert abs(r['phase_losses']['approach']+r['phase_losses']['grasp']+r['phase_losses']['lift']-r['phase_losses']['execution'])<1e-6
assert len(json.loads((O/'trace_audit.json').read_text()))==20
report={'runs':168,'matched_starts':24,'phase_boundary_episodes':60,'reviewed_trace_panels':20,'protocol_hash_matches':True,'identical_initial_geometry_within_start':True,'fixed_hold_and_lift_durations':True,'finite_state_traces':True,'health_accounting_consistent':True}
(O/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
