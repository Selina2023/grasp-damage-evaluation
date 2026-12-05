"""Descriptive matched-gain checks on fixed predictions, no fitting or selection."""
from pathlib import Path
import json
import numpy as np
P=Path(__file__).resolve().parent
rows=json.loads((P/'features.json').read_text());geo=json.loads((P/'geometry_audit.json').read_text());pred=json.loads((P/'predictions.json').read_text())
base={(r['episode'],r['target'],r['rate']):r for r in geo if r['cohort']=='test'and r['gain']==1 and r['offset_id']==0}
result={'analysis_status':'Descriptive follow-up of predeclared controller-response experiment; no models fitted or selected.','gains':{}}
by_gain={}
for gain in [.5,1.,2.]:
 rr=[r for r in rows if r['cohort']=='test'and r['gain']==gain and r['offset_id']==0 and r['phase']=='ramp_hold'];by_gain[gain]={(r['episode'],r['target'],r['rate']):r for r in rr};gg=[r for r in geo if r['cohort']=='test'and r['gain']==gain and r['offset_id']==0]
 delta=[np.linalg.norm(np.array(r['initial_rel'])-base[(r['episode'],r['target'],r['rate'])]['initial_rel'])*1000 for r in gg]
 pr=pred[f'center_gain_{gain:g}']['predictions']['trees_command_gripper']['probability']
 result['gains'][str(gain)]={'n':len(rr),'mean_phase_loss':float(np.mean([r['phase_loss']for r in rr])),'mean_gap_mm':float(np.mean([r['gap_mean']for r in rr])*1000),'median_gap_mm':float(np.median([r['gap_mean']for r in rr])*1000),'mean_qs_peak':float(np.mean([r['qs_peak']for r in rr])),'predicted_mean_damage_probability':float(np.mean(pr)),'observed_damage_fraction':float(np.mean([r['phase_loss']>=1 for r in rr])),'initial_alignment_shift_vs_gain1_median_mm':float(np.median(delta)),'initial_alignment_shift_vs_gain1_max_mm':float(max(delta))}
keys=list(by_gain[1]);result['matched_conditions']={'n_conditions':len(keys),'n_parent_starts':16,'gap_strictly_decreases_with_gain':sum(by_gain[.5][k]['gap_mean']>by_gain[1][k]['gap_mean']>by_gain[2][k]['gap_mean']for k in keys),'qs_peak_strictly_increases_with_gain':sum(by_gain[.5][k]['qs_peak']<by_gain[1][k]['qs_peak']<by_gain[2][k]['qs_peak']for k in keys)}
lookup={r['run_id']:r for r in rows if r['phase']=='ramp_hold'};errors={}
for gain in [.5,1.,2.]:
 scope=pred[f'center_gain_{gain:g}'];rr=[lookup[k]for k in scope['run_ids']];pp=scope['predictions']['trees_command_gripper'];y=np.array(scope['phase_loss']);pb=np.clip(pp['probability'],1e-6,1-1e-6);yb=y>=1;mae=abs(np.array(pp['severity'])-y);ll=-(yb*np.log(pb)+(1-yb)*np.log(1-pb));es=sorted({r['episode']for r in rr});errors[gain]={label:np.array([np.mean(v[[r['episode']==e for r in rr]])for e in es])for label,v in [('mae',mae),('logloss',ll)]}
ix=np.random.default_rng(2831204).integers(16,size=(2000,16));result['paired_error_increase_vs_gain1']={}
for gain in [.5,2.]:
 result['paired_error_increase_vs_gain1'][str(gain)]={}
 for metric in ['mae','logloss']:
  delta=errors[gain][metric]-errors[1][metric];result['paired_error_increase_vs_gain1'][str(gain)][metric]={'increase':float(delta.mean()),'conditional_16_start_ci95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
(P/'gain_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
