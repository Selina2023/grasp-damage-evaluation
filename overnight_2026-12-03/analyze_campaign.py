"""Predeclared grouped learning comparisons for the matched-geometry campaign.
Run after run_campaign.py completes. No test-outcome tuning or feature selection.
"""
import sys,os,json,hashlib,time,datetime
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from phase_analysis import measures
from sklearn.ensemble import ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,log_loss
from threadpoolctl import threadpool_limits
import joblib

def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(name,obj):
 p=HERE/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));t.replace(p)
def auc(y,s):return float(roc_auc_score(y,s)) if len(set(y))==2 else None
def ll(y,s):return float(log_loss(y,np.clip(s,1e-6,1-1e-6),labels=[False,True]))
def probability(model,X):
 p=model.predict_proba(X)
 return p[:,list(model.classes_).index(True)] if True in model.classes_ else np.zeros(len(X))
def arr(rows,keys):return np.array([[r[k] for k in keys] for r in rows],float)

def extract():
 manifest=read(HERE/'manifest.json');freeze=read(HERE/'FREEZE.json');assert digest(HERE/'protocol.json')==freeze['protocol_sha256'];assert digest(HERE/'manifest.json')==freeze['manifest_sha256'];assert digest(HERE/'run_campaign.py')==freeze['runner_sha256'];rows=[];geometry=[];run_meta=[]
 for item in manifest['runs']:
  p=HERE/'runs'/(item['run_id']+'.json');d=read(p);assert all(d[k]==v for k,v in item.items());assert d['finite'];trace=d['trace'];assert len([t for t in trace if t['phase']=='hold'])==20;assert len([t for t in trace if t['phase']=='lift'])==40;assert abs(sum(t['loss_increment']for t in trace)-d['loss'])<1e-8
  assert len(d['settle_trace'])==10;assert d['gain_after']==[1000*d['gain']]*2;assert d['bias_after']==[-1000*d['gain']]*2
  snap=d['snapshots'];pre=np.array(snap['pre_settle']['egg_pos']);post=np.array(snap['post_settle']['egg_pos']);base=np.array(snap['restored_approach']['egg_pos']);assert np.allclose(pre-base,[d['offset_x'],d['offset_y'],0],atol=1e-12)
  geometry.append(dict(item,pre_settle_egg=pre.tolist(),post_settle_egg=post.tolist(),settle_drift_m=(post-pre).tolist(),pre_penetration_mm=1000*snap['pre_settle']['contacts']['max_penetration_m'],post_penetration_mm=1000*snap['post_settle']['contacts']['max_penetration_m'],initial_rel=d['initial_relative_egg_eef']))
  run_meta.append({k:d[k] for k in ['run_id','episode','cohort','campaign','target','rate','offset_id','gain','loss','alt_loss','lift_success','drop_proxy','ramp_steps','runtime_s']})
  for phase in ['ramp_hold','hold','lift']:
   ts=[t for t in trace if (phase=='ramp_hold' and t['phase']!='lift')or t['phase']==phase];ap=np.array([t['aperture']for t in ts]);gap=np.maximum(ap-2*np.array([t['finger_target']for t in ts]),0);x=np.array([t['eef_pos']for t in ts]);e=np.array([t['egg_pos']for t in ts]);ix=[i for i,t in enumerate(trace)if(phase=='ramp_hold'and t['phase']!='lift')or t['phase']==phase];hstart=ts[0]['health']+ts[0]['loss_increment'];altstart=100 if ix[0]==0 else trace[ix[0]-1]['alt_health']
   row=dict(item,phase=phase,phase_loss=float(sum(t['loss_increment']for t in ts)),alt_phase_loss=float(altstart-ts[-1]['alt_health']),start_health=float(hstart),aperture_min=float(ap.min()),gap_mean=float(gap.mean()),gap_integral=float(gap.sum()*.05),command=-d['target'],qs_peak=float(max(t['qs']for t in ts)),impact_peak=float(max(t['impact']for t in ts)),lift_success=d['lift_success'],drop_proxy=d['drop_proxy'],total_loss=d['loss'],initial_rel_x=d['initial_relative_egg_eef'][0],initial_rel_y=d['initial_relative_egg_eef'][1],initial_rel_z=d['initial_relative_egg_eef'][2],**measures(x,e,ap,.05));rows.append(row)
 assert len(rows)==928*3
 train=[r for r in rows if r['phase']=='ramp_hold'and r['cohort']=='train'];test=[r for r in rows if r['phase']=='ramp_hold'and r['campaign']=='primary'and r['cohort']=='test'];assert len(train)==480 and len(test)==320;assert not {r['episode']for r in train}&{r['episode']for r in test}
 write('features.json',rows);write('geometry_audit.json',geometry);write('run_outcomes.json',run_meta)
 return rows,geometry,run_meta

def checkpoint(stage,detail=None):
 deadline=datetime.datetime.fromisoformat(read(HERE/'protocol.json')['hard_deadline_utc'].replace('Z','+00:00'))
 if datetime.datetime.now(datetime.timezone.utc)>=deadline:raise TimeoutError('Campaign wall-clock deadline reached')
 write('analysis_progress.json',{'stage':stage,'detail':detail,'updated_utc':utc(),'pid':os.getpid()})

def fit_models(train,protocol):
 models={};cv_results={};groups=np.array([r['episode']for r in train]);splits=list(GroupKFold(n_splits=6).split(np.zeros(len(train)),groups=groups));y=np.array([r['phase_loss']for r in train]);yb=y>=1
 for group,keys in protocol['feature_groups'].items():
  X=arr(train,keys);cv_results[group]={};models[group]={}
  for task in ['severity','classification']:
   target=y if task=='severity'else yb;trials=[]
   for leaf in [1,4,12]:
    checkpoint('training_only_model_selection',{'group':group,'task':task,'leaf':leaf})
    pred=np.zeros(len(train))
    for tr,va in splits:
     cls=ExtraTreesRegressor if task=='severity'else ExtraTreesClassifier
     model=cls(n_estimators=256,min_samples_leaf=leaf,max_features=1.,random_state=2831204,n_jobs=1);model.fit(X[tr],target[tr]);pred[va]=model.predict(X[va])if task=='severity'else probability(model,X[va])
    score=float(np.mean(abs(pred-y)))if task=='severity'else ll(yb,pred);trials.append({'min_samples_leaf':leaf,'cv_score':score})
   winner=min(trials,key=lambda t:t['cv_score'])['min_samples_leaf'];cls=ExtraTreesRegressor if task=='severity'else ExtraTreesClassifier;model=cls(n_estimators=256,min_samples_leaf=winner,max_features=1.,random_state=2831204,n_jobs=1).fit(X,target);models[group]['trees_'+task]=model
   linear=make_pipeline(StandardScaler(),Ridge(alpha=1)) if task=='severity'else make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=2831204));linear.fit(X,target);models[group]['linear_'+task]=linear;cv_results[group][task]={'trials':trials,'selected_leaf':winner}
   print('FIT',group,task,'leaf',winner,flush=True)
  write('training_cv.json',cv_results)
 joblib.dump(models,HERE/'trained_models.joblib');return models,cv_results

def predict(models,train,rows,protocol):
 out={}
 for group,keys in protocol['feature_groups'].items():
  X=arr(rows,keys)
  for family in ['trees','linear']:
   m=models[group];out[family+'_'+group]={'severity':np.clip(m[family+'_severity'].predict(X),0,100),'probability':np.clip(probability(m[family+'_classification'],X),1e-6,1-1e-6)}
 for label,keys in [('command_cell',['target','rate']),('assigned_cell',['target','rate','offset_id'])]:
  cells={tuple(r[k]for k in keys)for r in train};means={c:np.mean([r['phase_loss']for r in train if tuple(r[k]for k in keys)==c])for c in cells};probs={c:np.mean([r['phase_loss']>=1 for r in train if tuple(r[k]for k in keys)==c])for c in cells};out[label]={'severity':np.array([means[tuple(r[k]for k in keys)]for r in rows]),'probability':np.clip([probs[tuple(r[k]for k in keys)]for r in rows],1e-6,1-1e-6)}
 return out

def calibration(y,p):
 bins=[]
 for lo in np.arange(0,1,.1):
  hi=lo+.1;mask=(p>=lo)&(p<(hi if hi<.999 else 1.00001));n=int(mask.sum())
  bins.append({'lower':float(lo),'upper':float(hi),'n':n,'mean_probability':float(p[mask].mean())if n else None,'observed_fraction':float(np.mean(y[mask]))if n else None})
 return bins

def assess(rows,pred,B=2000):
 y=np.array([r['phase_loss']for r in rows]);yb=y>=1;episodes=sorted({r['episode']for r in rows});clusters=[np.flatnonzero([r['episode']==e for r in rows])for e in episodes];rng=np.random.default_rng(2831204);draws=rng.integers(len(episodes),size=(B,len(episodes)));res={'n':len(rows),'n_starts':len(episodes),'positive':int(yb.sum()),'models':{},'paired':{}}
 errors={};losses={};auc_boot={}
 # AUC intervals conditional on predictions, preserving all branches of each parent.
 for name,p in pred.items():
  ep=np.array([np.mean(abs(p['severity']-y)[ids])for ids in clusters]);lp=np.array([ll(yb[ids],p['probability'][ids])for ids in clusters]);errors[name]=ep;losses[name]=lp
  aucs=[]
  for draw in draws:
   ix=np.concatenate([clusters[i]for i in draw]);v=auc(yb[ix],p['probability'][ix]);aucs.append(np.nan if v is None else v)
  auc_boot[name]=np.array(aucs)
  res['models'][name]={'mae':float(ep.mean()),'logloss':float(lp.mean()),'auc':auc(yb,p['probability']),'valid_auc_bootstrap':int(np.isfinite(aucs).sum()),'auc_ci95':np.nanquantile(aucs,[.025,.975]).tolist()if np.any(np.isfinite(aucs))else None,'mae_ci95':np.quantile(ep[draws].mean(1),[.025,.975]).tolist(),'brier':float(np.mean((p['probability']-yb)**2)),'calibration_bins':calibration(yb,p['probability'])}
 for family in ['trees','linear']:
  for left,right in read(HERE/'protocol.json')['primary_paired_comparisons']:
   a=family+'_'+left;b=family+'_'+right;de=errors[a]-errors[b];dl=losses[a]-losses[b];da=auc_boot[b]-auc_boot[a];res['paired'][a+'_vs_'+b]={'mae_reduction':float(de.mean()),'mae_reduction_ci95':np.quantile(de[draws].mean(1),[.025,.975]).tolist(),'logloss_reduction':float(dl.mean()),'logloss_reduction_ci95':np.quantile(dl[draws].mean(1),[.025,.975]).tolist(),'auc_gain':None if res['models'][a]['auc']is None else res['models'][b]['auc']-res['models'][a]['auc'],'auc_gain_ci95':np.nanquantile(da,[.025,.975]).tolist()if np.any(np.isfinite(da))else None}
 raw={k:np.array([r[k]for r in rows])for k in ['jerk','gap_mean','command','qs_peak']};res['raw_auc']={k:auc(yb,v)for k,v in raw.items()};res['raw_auc_ci95']={};res['raw_valid_auc_bootstrap']={}
 for key,x in raw.items():
  vs=[]
  for draw in draws:
   ids=np.concatenate([clusters[i]for i in draw]);v=auc(yb[ids],x[ids]);
   if v is not None:vs.append(v)
  res['raw_auc_ci95'][key]=np.quantile(vs,[.025,.975]).tolist()if vs else None;res['raw_valid_auc_bootstrap'][key]=len(vs)
 return res

def cell_results(rows,preds):
 result={}
 for target in [.018,.020]:
  for rate in [.01,.04]:
   for offset in [None,0,1,2,3,4]:
    ix=np.array([i for i,r in enumerate(rows)if r['target']==target and r['rate']==rate and(offset is None or r['offset_id']==offset)],int)
    if not len(ix):continue
    y=np.array([rows[i]['phase_loss']for i in ix]);yb=y>=1
    result[f't{target}_r{rate}_o{offset}']={'n':len(ix),'positive':int(yb.sum()),'mean_loss':float(y.mean()),'n_starts':len({rows[i]['episode']for i in ix}),'raw_auc':{k:auc(yb,[rows[i][k]for i in ix])for k in ['jerk','gap_mean','command','qs_peak']},'models':{k:{'mae':float(np.mean(abs(v['severity'][ix]-y))),'auc':auc(yb,v['probability'][ix]),'logloss':ll(yb,v['probability'][ix])}for k,v in preds.items()}}
 return result

def main():
 start=time.time();checkpoint('feature_extraction');protocol=read(HERE/'protocol.json');rows,geometry,runmeta=extract();train=[r for r in rows if r['phase']=='ramp_hold'and r['cohort']=='train']
 with threadpool_limits(limits=1):models,cv=fit_models(train,protocol)
 scopes={'primary_test':[r for r in rows if r['phase']=='ramp_hold'and r['cohort']=='test'and r['campaign']=='primary']}
 for gain in [.5,1.,2.]:scopes[f'center_gain_{gain:g}']=[r for r in rows if r['phase']=='ramp_hold'and r['cohort']=='test'and r['offset_id']==0 and r['gain']==gain]
 result={'created_utc':utc(),'protocol_sha256':digest(HERE/'protocol.json'),'manifest_sha256':digest(HERE/'manifest.json'),'training_rows':len(train),'training_starts':24,'scopes':{},'cells':{},'outcomes':{},'sensitivity':{},'geometry':{}}
 savedpred={}
 for label,rr in scopes.items():
  checkpoint('heldout_evaluation',label)
  with threadpool_limits(limits=1):p=predict(models,train,rr,protocol)
  result['scopes'][label]=assess(rr,p);result['cells'][label]=cell_results(rr,p);savedpred[label]={'run_ids':[r['run_id']for r in rr],'phase_loss':[r['phase_loss']for r in rr],'predictions':{k:{a:b.tolist()for a,b in v.items()}for k,v in p.items()}};print('ASSESSED',label,flush=True);write('analysis.partial.json',result)
 for cohort in ['train','test']:
  mm=[r for r in runmeta if r['cohort']==cohort and r['campaign']=='primary'];result['outcomes'][cohort]={'n':len(mm),'full_run_damage':sum(r['loss']>=1 for r in mm),'alternate_full_run_damage':sum(r['alt_loss']>=1 for r in mm),'lifts':sum(r['lift_success']for r in mm),'drops':sum(r['drop_proxy']for r in mm)}
 for gain in [.5,2.]:
  mm=[r for r in runmeta if r['gain']==gain];result['outcomes'][f'gain_{gain}']={'n':len(mm),'full_run_damage':sum(r['loss']>=1 for r in mm),'lifts':sum(r['lift_success']for r in mm),'drops':sum(r['drop_proxy']for r in mm)}
 primary=scopes['primary_test']
 for convention in ['phase_loss','alt_phase_loss']:
  for threshold in [.1,1.,5.]:
   y=[r[convention]>=threshold for r in primary];result['sensitivity'][f'{convention}_{threshold}']={'n':len(primary),'positive':sum(y),'auc':{k:auc(y,[r[k]for r in primary])for k in ['jerk','gap_mean','command','qs_peak']}}
 for phase in ['hold','lift']:
  rr=[r for r in rows if r['phase']==phase and r['cohort']=='test'and r['campaign']=='primary'];y=[r['phase_loss']>=1 for r in rr];result['sensitivity'][phase]={'n':len(rr),'zero_start_health':sum(r['start_health']<=0 for r in rr),'positive':sum(y),'auc':{k:auc(y,[r[k]for r in rr])for k in ['jerk','gap_mean','command','qs_peak']}}
 for cohort in ['train','test']:
  gg=[g for g in geometry if g['cohort']==cohort and g['campaign']=='primary'];center={(g['episode'],g['target'],g['rate']):np.array(g['post_settle_egg'])for g in gg if g['offset_id']==0};err=[np.array(g['post_settle_egg'])-center[(g['episode'],g['target'],g['rate'])]-np.array([g['offset_x'],g['offset_y'],0])for g in gg];drift=np.linalg.norm([g['settle_drift_m']for g in gg],axis=1);retention=np.linalg.norm(err,axis=1);result['geometry'][cohort]={'max_post_penetration_mm':max(g['post_penetration_mm']for g in gg),'max_pre_penetration_mm':max(g['pre_penetration_mm']for g in gg),'median_settling_drift_mm':float(np.median(drift)*1000),'max_settling_drift_mm':float(max(drift)*1000),'median_offset_error_mm':float(np.median(retention)*1000),'max_offset_error_mm':float(max(retention)*1000),'offset_error_over_1mm_runs':int(sum(retention>.001))}
 result['analysis_runtime_s']=time.time()-start;write('analysis.json',result);write('predictions.json',savedpred);checkpoint('complete');print('COMPLETE_ANALYSIS',result['analysis_runtime_s'],flush=True)
if __name__=='__main__':main()
