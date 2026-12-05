"""Exploratory recorded-data analysis under MAIN_STUDY_PROTOCOL.md."""
from pathlib import Path
import json,os,warnings,csv
import h5py,numpy as np
from scipy.stats import spearmanr,rankdata
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/main_study';OUT.mkdir(exist_ok=True)
META={r['episode']:r for r in json.loads((ROOT/'results/episode_checks.json').read_text())}
CAND=['jerk','approach','closing'];FEATURES=['speed','distance']+CAND

def metrics(x,e,ap,dt):
 dist=np.linalg.norm(x-e,axis=1)
 return dict(jerk=float(np.percentile(np.linalg.norm(np.diff(x,n=3,axis=0),axis=1)/dt**3,95)),approach=float(np.percentile(np.maximum(0,-np.diff(dist)/dt),95)),closing=float(np.percentile(np.maximum(0,-np.diff(ap)/dt),95)),speed=float(np.linalg.norm(np.diff(x,axis=0),axis=1).mean()/dt),distance=float(dist.min()))

def bootcorr(x,y,seed=283,nboot=2000):
 rng=np.random.default_rng(seed);x=np.array(x);y=np.array(y);vals=[]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for _ in range(nboot):
   ix=rng.integers(len(x),size=len(x));v=spearmanr(x[ix],y[ix]).statistic
   if np.isfinite(v):vals.append(v)
  r=float(spearmanr(x,y).statistic)
 return dict(rho=r,ci95=np.quantile(vals,[.025,.975]).tolist() if vals else None,n=len(x))

def auc(x,y):
 x=np.asarray(x);y=np.asarray(y,dtype=bool);a=y.sum();b=len(y)-a
 return float((rankdata(x)[y].sum()-a*(a+1)/2)/(a*b)) if a and b else None

def smooth(a):
 b=a.copy();b[2:]=(a[2:]+a[1:-1]+a[:-2])/3;return b

variants={'primary':(.5,1.5,1,False),'short':(.25,.75,1,False),'long':(1.,2.,1,False),'10hz':(.5,1.5,2,False),'smooth3':(.5,1.5,1,True)}
rows=[];missing=[];full={};phase_checks=[]
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for name in sorted(f['data'],key=lambda n:int(n.split('_')[-1])):
  g=f['data/'+name];x=g['obs/robot0_eef_pos'][:].astype(float);e=g['obs/egg_pos'][:].astype(float);q=g['obs/robot0_gripper_qpos'][:].astype(float);ap=q[:,0]-q[:,1];h=g['obs/health'][:,0].astype(float);t=np.arange(len(h))*.05;dist=np.linalg.norm(x-e,axis=1);cl=np.r_[0,-np.diff(ap)/.05];ii=np.flatnonzero((dist<=.03)&(cl>.005));anchor=int(ii[0]) if len(ii) else -1
  infos=[json.loads(v)['egg']['egg_main']['mechanical'] for v in g['info/damage_info'][:]];qs=np.array([v['filtered_qs_forces'] for v in infos]);im=np.array([v['impact_forces'] for v in infos]);alt_loss=float(min(100,np.clip(im[1:]+qs[1:]-15,0,100).sum()))
  full[name]=dict(t=t,x=x,e=e,ap=ap,h=h,dist=dist,qs=qs,im=im,anchor=anchor)
  for variant,(before,after,stride,sm) in variants.items():
   if anchor<0 or t[anchor]-before<-.00001 or t[anchor]+after>t[-1]+.00001:missing.append([name,variant,'incomplete_window']);continue
   ids=np.arange(0,len(t),stride);ids=ids[(t[ids]>=t[anchor]-before-1e-8)&(t[ids]<=t[anchor]+after+1e-8)]
   xx,ee,aa=(smooth(x),smooth(e),smooth(ap)) if sm else (x,e,ap)
   row=dict(episode=name,feedback=int(META[name]['feedback']),variant=variant,anchor=anchor,start=int(ids[0]),end=int(ids[-1]),loss=float(h[0]-h[-1]),window_loss=float(h[ids[0]]-h[ids[-1]]),loss_before_window=float(h[0]-h[ids[0]]),alt_loss=alt_loss,**metrics(xx[ids],ee[ids],aa[ids],.05*stride));rows.append(row)
(OUT/'recorded_features.json').write_text(json.dumps(rows,indent=2));(OUT/'recorded_exclusions.json').write_text(json.dumps(missing,indent=2))
primary=[r for r in rows if r['variant']=='primary'];corr={}
for group in ['all','feedback','no_feedback']:
 rr=[r for r in primary if group=='all' or bool(r['feedback'])==(group=='feedback')];corr[group]={k:bootcorr([r[k] for r in rr],[r['loss'] for r in rr]) for k in FEATURES}
secondary={k:bootcorr([r[k] for r in primary],[r['window_loss'] for r in primary]) for k in CAND}
sens={v:{'n':len(rr:=[r for r in rows if r['variant']==v]),'rho':{k:float(spearmanr([r[k] for r in rr],[r['loss'] for r in rr]).statistic) for k in FEATURES}} for v in variants}
aucs={str(c):{k:auc([r[k] for r in primary],[r['loss']>=c for r in primary]) for k in CAND} for c in [.1,1,5]}

# Fixed stratified folds; only training-fold transformations are used.
def cv(seed):
 rng=np.random.default_rng(seed);n=len(primary);fold=np.empty(n,int)
 for fb in [0,1]:
  for damaged in [False,True]:
   ix=np.array([i for i,r in enumerate(primary) if r['feedback']==fb and (r['loss']>=1)==damaged]);rng.shuffle(ix);fold[ix]=np.arange(len(ix))%5
 y=np.array([r['loss'] for r in primary]);spec={'intercept':[],'feedback':['feedback'],'baseline':['speed','distance','feedback'],**{k:['speed','distance','feedback',k] for k in CAND}};errors={};preds={}
 for model,keys in spec.items():
  pred=np.zeros(n);X=np.array([[r[k] for k in keys] for r in primary]) if keys else np.empty((n,0))
  for ff in range(5):
   train=fold!=ff;test=~train;mu=X[train].mean(axis=0);sd=X[train].std(axis=0);sd[sd<1e-12]=1
   A=np.c_[np.ones(train.sum()),(X[train]-mu)/sd];B=np.c_[np.ones(test.sum()),(X[test]-mu)/sd];pen=np.eye(A.shape[1]);pen[0,0]=0;coef=np.linalg.solve(A.T@A+pen,A.T@y[train]);pred[test]=np.clip(B@coef,0,100)
  preds[model]=pred.tolist();errors[model]=abs(pred-y)
 result={'seed':seed,'mae':{k:float(v.mean()) for k,v in errors.items()},'delta_mae_improvement':{k:float(np.mean(errors['baseline']-errors[k])) for k in CAND}}
 if seed==2832026:
  for k in CAND:
   dif=errors['baseline']-errors[k];ix=rng.integers(n,size=(2000,n));result.setdefault('conditional_ci95',{})[k]=np.quantile(dif[ix].mean(axis=1),[.025,.975]).tolist()
  (OUT/'oof_predictions.json').write_text(json.dumps({'episodes':[r['episode'] for r in primary],'fold':fold.tolist(),'actual':y.tolist(),'predictions':preds},indent=2))
 return result
cvs=[cv(s) for s in [2832026,2832027,2832028,2832029,2832030]]
summary={'primary_n':len(primary),'correlations':corr,'window_loss_correlations':secondary,'sensitivity':sens,'auc':aucs,'cv':cvs,'preexisting_loss_ge1':sum(r['loss_before_window']>=1 for r in primary),'window_damage_ge1':sum(r['window_loss']>=1 for r in primary),'alternative_label_rho':{k:float(spearmanr([r[k] for r in primary],[r['alt_loss'] for r in primary]).statistic) for k in CAND}}
(OUT/'recorded_analysis.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

# Deterministic twenty-case trace audit; state traces only.
median=float(np.median([r['jerk'] for r in primary]));cells={}
for r in primary:cells.setdefault((r['feedback'],r['jerk']>=median,r['loss']>=1),[]).append(r)
selected=[]
while len(selected)<20:
 for cell in sorted(cells):
  if cells[cell] and len(selected)<20:selected.append(cells[cell].pop(0))
os.environ['MPLCONFIGDIR']=str(ROOT/'results/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
reviews=[]
for page in range(5):
 fig,axes=plt.subplots(4,3,figsize=(12,10),layout='constrained')
 for ri,r in enumerate(selected[page*4:(page+1)*4]):
  v=full[r['episode']];t=v['t'];anchor_t=t[r['anchor']];x=v['x'];jerk=np.r_[np.full(3,np.nan),np.linalg.norm(np.diff(x,n=3,axis=0),axis=1)/.05**3]
  axes[ri,0].plot(t,100-v['h'],color='#c66b46');axes[ri,0].set_ylabel('Loss');axes[ri,0].set_title(f"{r['episode']} | feedback={r['feedback']} | loss={r['loss']:.1f}")
  axes[ri,1].plot(t,jerk);axes[ri,1].set_ylabel('Jerk m/s³')
  axes[ri,2].plot(t,v['ap']*1000,label='Aperture mm');axes[ri,2].plot(t,v['qs'],label='QS load');axes[ri,2].legend(fontsize=7);axes[ri,2].set_ylabel('mm / model load')
  for ax in axes[ri]:ax.axvspan(t[r['start']],t[r['end']],alpha=.12,color='green');ax.axvline(anchor_t,color='k',lw=.6);ax.set_xlabel('Seconds')
  onset=np.flatnonzero(100-v['h']>=1);first=int(onset[0]) if len(onset) else None;peak=int(np.nanargmax(jerk));reviews.append(dict(episode=r['episode'],feedback=r['feedback'],loss=r['loss'],jerk=r['jerk'],high_jerk=r['jerk']>=median,anchor_frame=r['anchor'],first_damage_frame=first,jerk_peak_frame=peak,window_damage=r['window_loss'],prewindow_loss=r['loss_before_window'],peak_qs=float(v['qs'].max()),classification=('high_jerk_no_damage' if r['jerk']>=median and r['loss']<1 else 'low_jerk_damage' if r['jerk']<median and r['loss']>=1 else 'concordant'),note='State-trace review only; contact-load is part of outcome definition; no visual contact mechanism asserted.'))
 fig.savefig(OUT/f'trace_audit_{page+1}.png',dpi=120);plt.close(fig)
(OUT/'trace_audit.json').write_text(json.dumps(reviews,indent=2))
fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
for ax,key in zip(axes,CAND):
 for fb,label,c in [(0,'No feedback','#c66b46'),(1,'Feedback','#237a9b')]:
  rr=[r for r in primary if r['feedback']==fb];ax.scatter([r[key] for r in rr],[r['loss'] for r in rr],label=label,c=c,s=24,alpha=.8)
 ax.set(xlabel=key,ylabel='Final health loss',title=f"{key}: rho={corr['all'][key]['rho']:.2f}")
axes[0].legend(fontsize=8);fig.savefig(OUT/'recorded_associations.png',dpi=180)
