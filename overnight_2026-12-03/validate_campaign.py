"""Independent integrity and feature checks for the completed new campaign."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.stats import rankdata
P=Path(__file__).resolve().parent

def read(name):return json.loads((P/name).read_text())
def auc(y,x):
 y=np.asarray(y,bool);x=np.asarray(x,float)
 if not y.any()or y.all():return None
 return float((rankdata(x)[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))
def main():
 m=read('manifest.json');f=read('FREEZE.json');features=read('features.json');lookup={(r['run_id'],r['phase']):r for r in features};assert len(lookup)==928*3;assert len(set(r['run_id']for r in m['runs']))==928;errors={'health_accounting':0.,'damage_formula':0.,'gap_mean':0.,'jerk':0.};geometry_repeat={};meta=[]
 for item in m['runs']:
  d=read('runs/'+item['run_id']+'.json');t=d['trace'];health=100.;allv=[]
  for r in t:
   formula=float(np.clip(10*r['impact']+r['qs']-15,0,100));errors['damage_formula']=max(errors['damage_formula'],abs(formula-r['damage_potential_increment']));old=health;health=max(0,health-formula);errors['health_accounting']=max(errors['health_accounting'],abs(health-r['health']),abs(old-health-r['loss_increment']));allv.extend(r['eef_pos']+r['egg_pos']+[r['aperture'],r['qs'],r['impact'],r['health']])
  assert np.isfinite(allv).all();rise=np.array([r['egg_pos'][2]-d['initial_egg'][2]for r in t]);assert bool(min(rise[-5:])>=.05)==d['lift_success']
  for phase in ['ramp_hold','hold','lift']:
   tt=[r for r in t if(phase=='ramp_hold'and r['phase']!='lift')or r['phase']==phase];measured=np.mean([max(r['aperture']-2*r['finger_target'],0)for r in tt]);x=np.array([r['eef_pos']for r in tt]);jerk=np.percentile(np.linalg.norm(x[3:]-3*x[2:-1]+3*x[1:-2]-x[:-3],axis=1)/(.05**3),95);r=lookup[(d['run_id'],phase)];errors['gap_mean']=max(errors['gap_mean'],abs(measured-r['gap_mean']));errors['jerk']=max(errors['jerk'],abs(jerk-r['jerk']));assert abs(sum(s['loss_increment']for s in tt)-r['phase_loss'])<1e-9
  key=(d['episode'],d['offset_id'],d['gain']);init=np.r_[d['initial_egg'],d['initial_eef'],d['initial_aperture']]
  if key in geometry_repeat:assert np.max(abs(init-geometry_repeat[key]))<1e-12
  geometry_repeat[key]=init
  meta.append(d['run_id'])
 assert errors['health_accounting']<1e-8 and errors['damage_formula']<1e-8 and errors['gap_mean']<1e-10 and errors['jerk']<1e-7
 pred=read('predictions.json');analysis=read('analysis.json')
 for scope in analysis['scopes'].values():
  for model in scope['models'].values():assert sum(b['n']for b in model['calibration_bins'])==scope['n']
 p=pred['primary_test'];rows=[lookup[(k,'ramp_hold')]for k in p['run_ids']];y=np.array([r['phase_loss']for r in rows]);yb=y>=1;aucdiff=0.
 for name,values in p['predictions'].items():
  yy=np.array(values['severity']);pp=np.array(values['probability']);assert np.isfinite(yy).all()and np.isfinite(pp).all();a=analysis['scopes']['primary_test']['models'][name];assert abs(np.mean(abs(yy-y))-a['mae'])<1e-9;aucdiff=max(aucdiff,abs(auc(yb,pp)-a['auc']))
 assert aucdiff<1e-12
 hashes={k:hashlib.sha256((P/v).read_bytes()).hexdigest() for k,v in [('protocol_sha256','protocol.json'),('manifest_sha256','manifest.json'),('runner_sha256','run_campaign.py')]};assert all(hashes[k]==f[k]for k in hashes)
 result={'n_unique_runs':len(meta),'n_features':len(features),'finite':True,'calibration_bin_counts_match_all_denominators':True,'training_starts':len(m['training_starts']),'test_starts':len(m['test_starts']),'primary_test_runs':len(rows),'test_feedback_counts':{'feedback':sum(r['feedback']for r in m['test_starts']),'no_feedback':sum(not r['feedback']for r in m['test_starts'])},'max_errors':errors,'independent_auc_max_difference':aucdiff,'same_initialized_state_across_commands':True,'frozen_hashes_unchanged':hashes,'scope':'Integrity check of saved data and primary-test metrics; not an independent simulator replication'}
 (P/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
