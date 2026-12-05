"""Trace-motivated phase amendment; retain original window analysis."""
from pathlib import Path
import json,warnings,os
import h5py,numpy as np
from scipy.stats import spearmanr,rankdata
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/main_study';META={r['episode']:r for r in json.loads((ROOT/'results/episode_checks.json').read_text())}
CORE=['jerk','approach','closing'];EXT=['jerk_rms','jerk_max','acceleration','jerk_dimensionless']

def measures(x,e,ap,dt):
 dist=np.linalg.norm(x-e,axis=1);dx=np.diff(x,axis=0);j=np.linalg.norm(np.diff(x,n=3,axis=0),axis=1)/dt**3;T=(len(x)-1)*dt;L=np.linalg.norm(dx,axis=1).sum()
 return dict(jerk=float(np.percentile(j,95)),jerk_rms=float(np.sqrt(np.mean(j*j))),jerk_max=float(j.max()),acceleration=float(np.percentile(np.linalg.norm(np.diff(x,n=2,axis=0),axis=1)/dt**2,95)),jerk_dimensionless=float(T**5/L**2*np.sum(j*j)*dt) if L>=.001 else None,approach=float(np.percentile(np.maximum(0,-np.diff(dist)/dt),95)),closing=float(np.percentile(np.maximum(0,-np.diff(ap)/dt),95)),speed=float(L/T),distance=float(dist.min()),duration=T,path_length=float(L))

def correlation(rr,k,outcome='phase_loss',boots=1000):
 rr=[r for r in rr if r.get(k) is not None];x=np.array([r[k] for r in rr]);y=np.array([r[outcome] for r in rr]);rng=np.random.default_rng(283);vals=[]
 if len(rr)<4 or np.ptp(x)==0 or np.ptp(y)==0:return dict(n=len(rr),rho=None,ci95=None)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for _ in range(boots):
   ix=rng.integers(len(x),size=len(x));v=spearmanr(x[ix],y[ix]).statistic
   if np.isfinite(v):vals.append(v)
 return dict(n=len(rr),rho=float(spearmanr(x,y).statistic),ci95=np.quantile(vals,[.025,.975]).tolist())

def cv(rr,seed=2832026,extra_covariates=None):
 rng=np.random.default_rng(seed);n=len(rr);fold=np.empty(n,int);y=np.array([r['phase_loss'] for r in rr])
 for fb in [0,1]:
  for dam in [False,True]:
   ix=np.array([i for i,r in enumerate(rr) if r['feedback']==fb and (r['phase_loss']>=1)==dam],int);rng.shuffle(ix);fold[ix]=np.arange(len(ix))%5
 spec={'feedback':['feedback'],'baseline':(['speed','distance','duration','feedback']+(extra_covariates or [])),**{k:(['speed','distance','duration','feedback',k]+(extra_covariates or [])) for k in CORE+EXT if all(r.get(k) is not None for r in rr)}};err={}
 for name,keys in spec.items():
  X=np.array([[r[k] for k in keys] for r in rr]);pred=np.zeros(n)
  for ff in range(5):
   train=fold!=ff;test=~train
   if not test.any():continue
   mu=X[train].mean(0);sd=X[train].std(0);sd[sd<1e-12]=1;A=np.c_[np.ones(train.sum()),(X[train]-mu)/sd];B=np.c_[np.ones(test.sum()),(X[test]-mu)/sd];P=np.eye(A.shape[1]);P[0,0]=0;beta=np.linalg.solve(A.T@A+P,A.T@y[train]);pred[test]=np.clip(B@beta,0,100)
  err[name]=abs(pred-y)
 out={'seed':seed,'n':n,'mae':{k:float(v.mean()) for k,v in err.items()},'improvement':{k:float((err['baseline']-err[k]).mean()) for k in err if k not in ['feedback','baseline']}}
 if seed==2832026:
  idx=rng.integers(n,size=(2000,n));out['conditional_ci95']={k:np.quantile((err['baseline']-err[k])[idx].mean(1),[.025,.975]).tolist() for k in out['improvement']}
 return out

def smooth(x):
 y=x.copy();y[2:]=(x[2:]+x[1:-1]+x[:-2])/3;return y

def main():
 rows=[];bounds=[];exclusions=[]
 with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
  for name in sorted(f['data'],key=lambda n:int(n.split('_')[-1])):
   g=f['data/'+name];x=g['obs/robot0_eef_pos'][:].astype(float);e=g['obs/egg_pos'][:].astype(float);q=g['obs/robot0_gripper_qpos'][:].astype(float);ap=q[:,0]-q[:,1];h=g['obs/health'][:,0].astype(float);a=g['actions'][:];dist=np.linalg.norm(x-e,axis=1);mov=np.flatnonzero(np.r_[0,np.linalg.norm(np.diff(x,axis=0),axis=1)/.05]>.01);begin=int(mov[0]) if len(mov) else 0;cl=np.flatnonzero((dist<=.03)&(a[:,6]>-.99));close=int(cl[0]) if len(cl) else None
   if close is None:exclusions.append([name,'missing_closure']);continue
   li=np.flatnonzero((np.arange(len(h))>=close)&(e[:,2]>=.97));lift=int(li[0]) if len(li) else None
   if lift is None:exclusions.append([name,'missing_lift']);continue
   begin=min(begin,close);phases={'approach':(max(0,begin-1),close),'grasp':(close,lift),'lift':(lift,len(h)-1),'execution':(max(0,begin-1),len(h)-1)};bounds.append(dict(episode=name,start=begin,closure=close,lift=lift,end=len(h)-1,loss_before_start=float(h[0]-h[max(0,begin-1)]),phase_losses={p:float(h[s]-h[t]) for p,(s,t) in phases.items()}))
   for phase,(s,t) in phases.items():
    for variant in ['native','10hz','smooth3']:
     stride=2 if variant=='10hz' else 1;ix=np.arange(s,t+1,stride)
     if len(ix)<4:exclusions.append([name,phase,variant,'too_short']);continue
     xx,ee,aa=(smooth(x),smooth(e),smooth(ap)) if variant=='smooth3' else (x,e,ap)
     rows.append(dict(episode=name,feedback=int(META[name]['feedback']),phase=phase,variant=variant,start=s,end=t,phase_loss=float(h[s]-h[t]),final_loss=float(h[0]-h[-1]),**measures(xx[ix],ee[ix],aa[ix],.05*stride)))
 (OUT/'phase_features.json').write_text(json.dumps(rows,indent=2));(OUT/'phase_boundaries.json').write_text(json.dumps(bounds,indent=2));(OUT/'phase_exclusions.json').write_text(json.dumps(exclusions,indent=2))
 summary={}
 for phase in ['approach','grasp','lift','execution']:
  rr=[r for r in rows if r['phase']==phase and r['variant']=='native'];summary[phase]={'n':len(rr),'damaged_ge1':sum(r['phase_loss']>=1 for r in rr),'total_loss':sum(r['phase_loss'] for r in rr),'correlations':{}}
  for group in ['all','feedback','no_feedback']:
   ss=[r for r in rr if group=='all' or bool(r['feedback'])==(group=='feedback')];summary[phase]['correlations'][group]={k:correlation(ss,k,boots=2000 if k in CORE else 1000) for k in CORE+EXT}
  summary[phase]['cv']=[cv(rr,s) for s in range(2832026,2832031)]
  summary[phase]['sensitivity']={v:{k:correlation([r for r in rows if r['phase']==phase and r['variant']==v],k,boots=200) for k in CORE+EXT} for v in ['10hz','smooth3']}
 (OUT/'phase_analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps({p:{'n':v['n'],'damage':v['damaged_ge1'],'loss':v['total_loss'],'rho':{k:x['rho'] for k,x in v['correlations']['all'].items()},'cv':v['cv'][0]} for p,v in summary.items()},indent=2))
if __name__=='__main__':main()
