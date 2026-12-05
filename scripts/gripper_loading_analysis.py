"""Exploratory gripper/loading analysis; grouped by original start, same-phase outcomes."""
from phase_analysis import ROOT,measures
from analyze_controlled import auc
from pathlib import Path
import json,numpy as np,warnings,os
from scipy.stats import spearmanr
OUT=ROOT/'results/gripper_loading';OUT.mkdir(exist_ok=True)
SRC=ROOT/'results/main_study'
KEYS=['jerk','jerk_dimensionless','closing','tightness','gap_mean','gap_integral','qs_peak','qs_integral','impact_peak','contact_duration']
ARM=['jerk','acceleration','speed','distance','duration']
GRIP=['target','rate','aperture_min','gap_mean','gap_integral','closing']
LOAD=['qs_peak','qs_integral','impact_peak']

def ci(a):return np.quantile(a,[.025,.975]).tolist() if len(a) else None

def assess(rr,boots=1000):
 out={};episodes=sorted(set(r['episode'] for r in rr));rng=np.random.default_rng(2831201);ixs=rng.integers(len(episodes),size=(boots,len(episodes)))
 for k in KEYS:
  valid=[r for r in rr if r[k] is not None];x=np.array([r[k] for r in valid]);y=np.array([r['phase_loss'] for r in valid]);a=auc(x,y>=1);av=[];rv=[]
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   rho=float(spearmanr(x,y).statistic) if len(x)>3 and np.ptp(x)>0 and np.ptp(y)>0 else None
   if a is not None:
    groups=[np.array([i for i,r in enumerate(valid) if r['episode']==e],int) for e in episodes]
    for ids in ixs:
     ids=np.concatenate([groups[i] for i in ids]);aa=auc(x[ids],y[ids]>=1)
     if aa is not None:av.append(aa)
     v=spearmanr(x[ids],y[ids]).statistic
     if np.isfinite(v):rv.append(v)
  out[k]={'n':len(valid),'rho':rho,'rho_cluster_ci95':ci(rv),'auc':a,'auc_cluster_ci95':ci(av)}
 return out

def cv(rr):
 episodes=sorted(set(r['episode'] for r in rr));y=np.array([r['phase_loss'] for r in rr]);conditions=sorted(set(r['condition'] for r in rr));pred={}
 specs={'raw_jerk':['jerk'],'command_linear':['target','rate'],'arm':ARM,'arm_gripper':ARM+GRIP,'arm_gripper_loading':ARM+GRIP+LOAD,'gripper_gap':['gap_mean'],'contact_only':LOAD}
 for label,keys in specs.items():
  X=np.array([[r[k] for k in keys] for r in rr]);p=np.zeros(len(rr))
  for e in episodes:
   test=np.array([r['episode']==e for r in rr]);train=~test;mu=X[train].mean(0);sd=X[train].std(0);sd[sd<1e-10]=1;A=np.c_[np.ones(train.sum()),(X[train]-mu)/sd];B=np.c_[np.ones(test.sum()),(X[test]-mu)/sd];P=np.eye(A.shape[1]);P[0,0]=0;beta=np.linalg.solve(np.einsum("ni,nj->ij",A,A)+P,np.einsum("ni,n->i",A,y[train]));p[test]=np.clip(np.einsum("ni,i->n",B,beta),0,100)
  assert np.isfinite(p).all();pred[label]=p
 # Strong baseline: average other-start loss in the identical command condition.
 pred['command_cell_mean']=np.array([np.mean([s['phase_loss'] for s in rr if s['condition']==r['condition'] and s['episode']!=r['episode']]) for r in rr])
 # Ask whether measurements explain residuals beyond the categorical command setting.
 for label,keys in [('command_plus_gripper',['gap_mean','gap_integral','aperture_min','closing']),('command_plus_loading',LOAD)]:
  X=np.array([[r[k] for k in keys] for r in rr]);p=np.zeros(len(rr))
  for e in episodes:
   test=np.array([r['episode']==e for r in rr]);train=~test;means={c:y[train & np.array([r['condition']==c for r in rr])].mean() for c in conditions};base=np.array([means[r['condition']] for r in rr]);xm={c:X[train & np.array([r['condition']==c for r in rr])].mean(0) for c in conditions};Z=X-np.array([xm[r['condition']] for r in rr]);sd=Z[train].std(0);sd[sd<1e-10]=1;A=Z[train]/sd;B=Z[test]/sd;beta=np.linalg.solve(np.einsum("ni,nj->ij",A,A)+np.eye(A.shape[1]),np.einsum("ni,n->i",A,y[train]-base[train]));p[test]=np.clip(base[test]+np.einsum("ni,i->n",B,beta),0,100)
  assert np.isfinite(p).all();pred[label]=p
 errors={k:np.array([np.mean(abs(v-y)[[r['episode']==e for r in rr]]) for e in episodes]) for k,v in pred.items()};rng=np.random.default_rng(2831201);ix=rng.integers(len(episodes),size=(2000,len(episodes)));out={}
 for k,err in errors.items():
  dif=errors['command_cell_mean']-err;out[k]={'mae':float(err.mean()),'improvement_vs_command_cell':float(dif.mean()),'conditional_cluster_ci95':ci(dif[ix].mean(1))}
 return out,{k:v.tolist() for k,v in pred.items()}

def main():
 runs=json.loads((SRC/'controlled_summary.json').read_text())['runs'];rows=[];check=[];positive=qsdom=imponly=0;maxerr=0
 for meta in runs:
  d=json.loads((SRC/f"{meta['episode']}_{meta['condition']}.json").read_text());tr=d['trace']
  for t in tr:
   expected=float(np.clip(10*t['impact']+t['qs']-15,0,100));maxerr=max(maxerr,abs(expected-t['damage_potential_increment']))
   if t['loss_increment']>0:
    positive+=1;qsdom+=t['qs']>10*t['impact'];imponly+=t['qs']<=15
  for phase in ['ramp_hold','hold','lift']:
   ts=[t for t in tr if (phase=='ramp_hold' and t['phase']!='lift') or t['phase']==phase];x=np.array([t['eef_pos'] for t in ts]);e=np.array([t['egg_pos'] for t in ts]);ap=np.array([t['aperture'] for t in ts]);gap=np.maximum(ap-2*np.array([t['finger_target'] for t in ts]),0);qs=np.array([t['qs'] for t in ts]);im=np.array([t['impact'] for t in ts]);starthealth=ts[0]['health']+ts[0]['loss_increment']
   row=dict(episode=d['episode'],condition=d['condition'],target=d['target'],rate=d['rate'] or 0,phase=phase,lift_success=d['lift_success'],phase_loss=sum(t['loss_increment'] for t in ts),health_start=starthealth,aperture_min=float(ap.min()),tightness=float(-ap.min()),gap_mean=float(gap.mean()),gap_integral=float(gap.sum()*.05),qs_peak=float(qs.max()),qs_integral=float(qs.sum()*.05),impact_peak=float(im.max()),contact_duration=sum(bool(t['contacts']) for t in ts)*.05,qs_only_loss=float(min(starthealth,np.clip(qs-15,0,100).sum())),impact_only_loss=float(min(starthealth,np.clip(10*im-15,0,100).sum())),**measures(x,e,ap,.05))
   assert np.isfinite([v for v in row.values() if isinstance(v,(int,float))]).all();rows.append(row)
 assert len(rows)==504;assert maxerr<1e-8
 within={}
 for ph in ['ramp_hold','hold','lift']:
  rr=[r for r in rows if r['phase']==ph and r['target']==.02]
  within[ph]={'positive_branches':sum(r['phase_loss']>=1 for r in rr),'positive_starts':sorted(set(r['episode'] for r in rr if r['phase_loss']>=1)),'loss_sum':sum(r['phase_loss'] for r in rr),'by_rate':{str(rate):{k:auc([r[k] for r in rr if r['rate']==rate],[r['phase_loss']>=1 for r in rr if r['rate']==rate]) for k in ['jerk','gap_mean','qs_peak']} for rate in [.01,.04]}}
 (OUT/'within_moderate.json').write_text(json.dumps(within,indent=2))
 (OUT/'features.json').write_text(json.dumps(rows,indent=2,allow_nan=False));primary=[r for r in rows if r['phase']=='ramp_hold'];summary={}
 for phase in ['ramp_hold','hold','lift']:
  rr=[r for r in rows if r['phase']==phase];summary[phase]={c:{'n':len(ss),'phase_loss_mean':np.mean([r['phase_loss'] for r in ss]),'damaged':sum(r['phase_loss']>=1 for r in ss),'saturated_start':sum(r['health_start']<=0 for r in ss),'gap_mean_mm':1000*np.mean([r['gap_mean'] for r in ss]),'median_jerk':np.median([r['jerk'] for r in ss]),'qs_peak_mean':np.mean([r['qs_peak'] for r in ss]),'qs_integral_mean':np.mean([r['qs_integral'] for r in ss])} for c in sorted(set(r['condition'] for r in rr)) if (ss:=[r for r in rr if r['condition']==c])}
 assessments={'all_ramp_hold':assess(primary),'active_ramp_hold':assess([r for r in primary if r['lift_success']]),'moderate_ramp_hold':assess([r for r in primary if r['target']==.02]),'lift_positive_start':assess([r for r in rows if r['phase']=='lift' and r['health_start']>0]),'hold_positive_start':assess([r for r in rows if r['phase']=='hold' and r['health_start']>0])}
 cvs={};predictions={}
 for scope,rr in [('all',primary),('active',[r for r in primary if r['lift_success']]),('moderate',[r for r in primary if r['target']==.02])]:cvs[scope],predictions[scope]=cv(rr)
 attribution={'positive_loss_steps':positive,'qs_dominant_steps':int(qsdom),'positive_loss_steps_qs_le15':int(imponly),'max_damage_formula_error':maxerr,'ramp_hold_damaged':sum(r['phase_loss']>=1 for r in primary),'qs_only_damaged':sum(r['qs_only_loss']>=1 for r in primary),'impact_only_damaged':sum(r['impact_only_loss']>=1 for r in primary),'total_lift_loss':sum(r['phase_loss'] for r in rows if r['phase']=='lift')}
 out={'summary':summary,'assessments':assessments,'grouped_cv':cvs,'attribution':attribution}
 (OUT/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False));(OUT/'predictions.json').write_text(json.dumps(predictions,indent=2));print(json.dumps({'attribution':attribution,'cv':cvs,'active_auc':{k:v['auc'] for k,v in assessments['active_ramp_hold'].items()},'moderate_auc':{k:v['auc'] for k,v in assessments['moderate_ramp_hold'].items()}},indent=2))
 os.environ['MPLCONFIGDIR']=str(ROOT/'results/mpl');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
 for ax,key,title,scale in zip(axs,['jerk','gap_mean','qs_peak'],['Arm jerk (m/s³)','Mean aperture discrepancy (mm)','Peak quasi-static load (N)'],[1,1000,1]):
  for target,color,label in [(.024,'#398e77','24 mm'),(.02,'#4782ac','20 mm'),(0,'#ca724f','Full closure'),(.04,'#777777','Open')]:
   rr=[r for r in primary if r['target']==target];ax.scatter([r[key]*scale for r in rr],[r['phase_loss'] for r in rr],s=20,alpha=.65,color=color,label=label)
  ax.set(xlabel=title,ylabel='Ramp + hold health loss')
 axs[0].legend(fontsize=8);fig.savefig(OUT/'signal_comparison.png',dpi=180)
if __name__=='__main__':main()
