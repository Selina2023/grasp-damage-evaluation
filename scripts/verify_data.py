"""Reproduce data checks and audit logged damage; no policy-performance claim."""
from pathlib import Path
import hashlib,json,csv
import h5py,numpy as np
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
def fingerprint(g):
 return hashlib.sha256(g['actions'][:].tobytes()+g['states'][:].tobytes()).hexdigest()
with h5py.File(ROOT/'data/pick_egg_with_feedback.hdf5') as f:
 feedback={fingerprint(g) for g in f['data'].values()}
rows=[]; checks=[];seen=set(); step_sizes=[];formula_err=[];health_err=[]; onset_lags=[]
with h5py.File(ROOT/'data/pick_egg_all.hdf5') as f:
 for name in sorted(f['data'],key=lambda x:int(x.split('_')[-1])):
  g=f['data'][name];n=len(g['actions']);fp=fingerprint(g)
  names=list(g.attrs['health_list_link_names']); idx=names.index('egg@egg_main')
  h=g['obs/health'][:,idx];x=g['obs/robot0_eef_pos'][:];egg=g['obs/egg_pos'][:];q=g['obs/robot0_gripper_qpos'][:];t=g['states'][:,0]
  dt=np.diff(t);step_sizes.extend(dt.tolist()); bad=[]
  def check_ds(k,o):
   if isinstance(o,h5py.Dataset):
    if len(o)!=n:bad.append(k+':length')
    if o.dtype.kind in 'fiu' and not np.isfinite(o[:]).all():bad.append(k+':nonfinite')
  g.visititems(check_ds)
  info=[json.loads(v)['egg']['egg_main']['mechanical'] for v in g['info/damage_info'][:]]
  impact=np.array([v['impact_forces'] for v in info]);qs=np.array([v['filtered_qs_forces'] for v in info]);dmg=np.array([v['damage'] for v in info]);calc=np.clip(10*impact+qs-15,0,100)
  formula_err.extend(abs(calc-dmg)); health_err.extend(abs(h[1:]-np.maximum(0,h[:-1]-dmg[1:])))
  onset=np.flatnonzero(h[0]-h>=1); onset=int(onset[0]) if len(onset) else -1
  loss=float(h[0]-h[-1]);jerk=np.linalg.norm(np.diff(x,n=3,axis=0),axis=1)/.05**3
  speed=np.linalg.norm(np.diff(x,axis=0),axis=1)/.05;distance=np.linalg.norm(x-egg,axis=1)
  aperture=q[:,0]-q[:,1]; closing=np.maximum(0,-np.diff(aperture)/.05)
  near=distance[1:]<.10
  anchors=np.flatnonzero(near & (closing>.005)); anchor=int(anchors[0]+1) if len(anchors) else -1
  r=dict(episode=name,feedback=fp in feedback,frames=n,loss=loss,onset=onset,anchor=anchor,health_start=float(h[0]),health_end=float(h[-1]),health_increases=int(np.sum(np.diff(h)>1e-8)),jerk_p95=float(np.percentile(jerk,95)),speed_mean=float(speed.mean()),distance_min=float(distance.min()),closing_p95=float(np.percentile(closing[near],95)) if near.any() else None,impact_max=float(impact.max()),qs_max=float(qs.max()),damage_formula_maxerr=float(np.max(abs(calc-dmg))),duplicate=fp in seen,issues=bad)
  if anchor>=10 and anchor+20<n:
   a,b=anchor-10,anchor+21
   r.update(window_jerk_p95=float(np.percentile(jerk[max(a-3,0):b-3],95)),window_speed=float(speed[a:b-1].mean()),window_distance=float(distance[a:b].min()),window_closing=float(np.percentile(closing[a:b-1],95)),window_loss=float(h[a]-h[b-1]))
  rows.append(r);seen.add(fp)
  if onset>=0:onset_lags.append(n-1-onset)
summary={'episodes':len(rows),'frames':sum(r['frames'] for r in rows),'feedback_matched':sum(r['feedback'] for r in rows),'unique':len(seen),'damage_counts':{str(c):sum(r['loss']>=c for r in rows) for c in [.1,1,5]},'dt_min':min(step_sizes),'dt_max':max(step_sizes),'health_increase_episodes':sum(r['health_increases']>0 for r in rows),'health_initial_range':[min(r['health_start'] for r in rows),max(r['health_start'] for r in rows)],'formula_max_abs_error':max(formula_err),'health_update_max_abs_error':max(health_err),'median_frames_after_1pt_loss':float(np.median(onset_lags)),'complete_anchor_windows':sum('window_loss' in r for r in rows),'issues':[r for r in rows if r['issues'] or r['duplicate']]}
for group in ['all','feedback','no_feedback']:
 rr=[r for r in rows if group=='all' or r['feedback']==(group=='feedback')];y=np.array([r['loss'] for r in rr]);summary[group]={'n':len(rr),'damage_ge1':sum(y>=1).item(),'mean_loss':float(y.mean()),'median_loss':float(np.median(y)),'correlations':{}}
 for k in ['jerk_p95','frames','speed_mean','distance_min','closing_p95','impact_max','qs_max','window_jerk_p95','window_speed','window_distance','window_closing']:
  ss=[r for r in rr if r.get(k) is not None];xx=[r[k] for r in ss];yy=[r['loss'] for r in ss]
  summary[group]['correlations'][k]={'n':len(ss),'spearman':float(spearmanr(xx,yy).statistic),'pearson':float(np.corrcoef(xx,yy)[0,1])}
manifest={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in (ROOT/'data').glob('*.hdf5')}
(OUT/'data_manifest.json').write_text(json.dumps(manifest,indent=2));(OUT/'data_verification.json').write_text(json.dumps(summary,indent=2));(OUT/'episode_checks.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(summary,indent=2))
