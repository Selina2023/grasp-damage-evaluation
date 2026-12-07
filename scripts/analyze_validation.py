"""Evaluate fixed scores and trained predictors on the 96-run validation set."""
from phase_analysis import ROOT,measures
from analyze_controlled import auc
from gripper_loading_analysis import ARM,GRIP,LOAD
from pathlib import Path
import json,hashlib,numpy as np
P=ROOT/'results/validation_study';rng=np.random.default_rng(2831202)

def interval(v):return np.quantile(v,[.025,.975]).tolist() if v else None

def ranks(rr,B=2000):
 es=sorted(set(r['episode'] for r in rr));groups=[np.array([i for i,r in enumerate(rr) if r['episode']==e],int) for e in es];y=np.array([r['phase_loss']>=1 for r in rr]);keys=['jerk','gap_mean','command','qs_peak'];xx={k:np.array([r[k] for r in rr]) for k in keys};base={k:auc(v,y) for k,v in xx.items()};boots={k:[] for k in keys};diffs={k:[] for k in ['jerk','command']}
 for ids in rng.integers(len(es),size=(B,len(es))):
  ix=np.concatenate([groups[i] for i in ids]);a={k:auc(v[ix],y[ix]) for k,v in xx.items()}
  if a['jerk'] is None:continue
  for k in keys:boots[k].append(a[k])
  for k in diffs:diffs[k].append(a['gap_mean']-a[k])
 return {'n':len(rr),'positive':int(y.sum()),'positive_starts':len(set(r['episode'] for r in rr if r['phase_loss']>=1)),'auc':base,'ci95':{k:interval(v) for k,v in boots.items()},'valid_bootstrap':len(boots['jerk']),'gap_minus':{k:{'difference':None if base[k] is None else base['gap_mean']-base[k],'ci95':interval(v)} for k,v in diffs.items()}}

def main():
 summary=json.loads((P/'controlled_summary.json').read_text());runs=summary['runs'];sel=json.loads((P/'selection.json').read_text());assert len(runs)==96 and len(set((r['episode'],r['condition']) for r in runs))==96;assert sel['protocol_sha256']==hashlib.sha256((ROOT/'VALIDATION_PROTOCOL.md').read_bytes()).hexdigest()
 old=json.loads((ROOT/'results/main_study/selection.json').read_text());oldids={r[0] for r in old['selected']}|{f'demo_{i}' for i in range(0,60,5)};assert not oldids&{r['episode'] for r in runs};rows=[]
 for m in runs:
  d=json.loads((P/f"{m['episode']}_{m['condition']}.json").read_text());tr=d['trace'];assert d['finite'];assert sum(t['phase']=='hold' for t in tr)==20 and sum(t['phase']=='lift' for t in tr)==40;assert abs(sum(t['loss_increment'] for t in tr)-d['loss'])<1e-8
  for phase in ['ramp_hold','hold','lift']:
   ts=[t for t in tr if (phase=='ramp_hold' and t['phase']!='lift') or t['phase']==phase];ap=np.array([t['aperture'] for t in ts]);gap=np.maximum(ap-2*np.array([t['finger_target'] for t in ts]),0);q=np.array([t['qs'] for t in ts]);start=ts[0]['health']+ts[0]['loss_increment']
   row=dict(episode=d['episode'],condition=d['condition'],target=d['target'],rate=d['rate'],phase=phase,health_start=start,phase_loss=sum(t['loss_increment'] for t in ts),command=-d['target'],aperture_min=float(ap.min()),gap_mean=float(gap.mean()),gap_integral=float(gap.sum()*.05),qs_peak=float(q.max()),qs_integral=float(q.sum()*.05),impact_peak=max(t['impact'] for t in ts),**measures(np.array([t['eef_pos'] for t in ts]),np.array([t['egg_pos'] for t in ts]),ap,.05));rows.append(row)
 primary=[r for r in rows if r['phase']=='ramp_hold'];scopes={'all':primary,'known':[r for r in primary if r['target'] in [.024,.020]],'new':[r for r in primary if r['target'] in [.022,.018]]};result={s:ranks(rr) for s,rr in scopes.items()};cells={}
 for c in sorted(set(r['condition'] for r in primary)):
  rr=[r for r in primary if r['condition']==c];mm=[r for r in runs if r['condition']==c];cells[c]={**ranks(rr,B=0),'lift':sum(r['lift_success'] for r in mm),'total_damaged':sum(r['loss']>=1 for r in mm),'mean_total_loss':float(np.mean([r['loss'] for r in mm])),'mean_phase_loss':float(np.mean([r['phase_loss'] for r in rr]))}
 informative=[c for c,v in cells.items() if v['auc']['jerk'] is not None];macro={k:float(np.mean([cells[c]['auc'][k] for c in informative])) for k in ['jerk','gap_mean','command','qs_peak']} if informative else None
 normalized={}
 for s,rr in scopes.items():
  rr=[r for r in rr if r['jerk_dimensionless'] is not None];normalized[s]={'n_common':len(rr),'auc':{k:auc([r[k] for r in rr],[r['phase_loss']>=1 for r in rr]) for k in ['jerk','gap_mean','command','jerk_dimensionless']}}
 train=[r for r in json.loads((ROOT/'results/gripper_loading/features.json').read_text()) if r['phase']=='ramp_hold'];yt=np.array([r['phase_loss'] for r in train]);yv=np.array([r['phase_loss'] for r in primary]);pred={}
 for label,keys in {'raw_jerk':['jerk'],'arm':ARM,'arm_gripper':ARM+GRIP,'arm_gripper_loading':ARM+GRIP+LOAD}.items():
  X=np.array([[r[k] for k in keys] for r in train]);V=np.array([[r[k] for k in keys] for r in primary]);mu=X.mean(0);sd=X.std(0);sd[sd<1e-10]=1;A=np.c_[np.ones(len(X)),(X-mu)/sd];C=np.c_[np.ones(len(V)),(V-mu)/sd];reg=np.eye(A.shape[1]);reg[0,0]=0;beta=np.linalg.lstsq(np.r_[A,reg],np.r_[yt,np.zeros(A.shape[1])],rcond=None)[0];p=np.einsum('ni,i->n',C,beta);assert np.isfinite(p).all();pred[label]=np.clip(p,0,100)
 pred['command_interpolation']=np.array([np.interp(r['target'],[0,.020,.024],[np.mean([v['phase_loss'] for v in train if v['target']==t and v['rate']==r['rate']]) for t in [0,.020,.024]]) for r in primary]);sev={}
 for scope,rr in scopes.items():
  inds=[i for i,r in enumerate(primary) if r in rr];es=sorted(set(primary[i]['episode'] for i in inds));errors={k:np.array([np.mean(abs(p-yv)[[i for i in inds if primary[i]['episode']==e]]) for e in es]) for k,p in pred.items()};ix=rng.integers(len(es),size=(2000,len(es)));sev[scope]={k:{'mae':float(er.mean()),'improvement_over_command':float((errors['command_interpolation']-er).mean()),'conditional_ci95':interval((errors['command_interpolation']-er)[ix].mean(1).tolist())} for k,er in errors.items()}
 phases={phase:ranks([r for r in rows if r['phase']==phase and r['health_start']>0]) for phase in ['hold','lift']}
 sensitivities={str(t):{c:sum(r['loss']>=t for r in runs if r['condition']==c) for c in cells} for t in [.1,1,5]}
 out={'protocol_hash':sel['protocol_sha256'],'n_runs':96,'n_starts':12,'all_finite':True,'prior_controlled_start_overlap':0,'lift_success':sum(r['lift_success'] for r in runs),'total_damaged':sum(r['loss']>=1 for r in runs),'alternative_time_damaged':sum(r['alt_loss']>=1 for r in runs),'ranking':result,'cells':cells,'informative_cells':informative,'macro_cell_auc':macro,'normalized_common_sample':normalized,'severity':sev,'secondary_phases_positive_start_health':phases,'threshold_sensitivity':sensitivities}
 (P/'features.json').write_text(json.dumps(rows,indent=2,allow_nan=False));(P/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False));(P/'severity_predictions.json').write_text(json.dumps({k:p.tolist() for k,p in pred.items()},indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
