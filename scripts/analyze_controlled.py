"""Clustered analysis of all 168 simulator runs."""
from phase_analysis import measures,ROOT,OUT,CORE,EXT
import json,numpy as np,warnings,os
from scipy.stats import spearmanr,rankdata

def auc(x,y):
 x=np.array(x);y=np.array(y,bool);a=y.sum();b=len(y)-a
 return float((rankdata(x)[y].sum()-a*(a+1)/2)/(a*b)) if a and b else None

def interval(values):return np.quantile(values,[.025,.975]).tolist() if len(values) else None

def wilson(k,n):
 z=1.95996398454;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [c-h,c+h]

def main():
 summary=json.loads((OUT/'controlled_summary.json').read_text());runs=summary['runs'];assert len(runs)==168
 episodes=sorted(set(r['episode'] for r in runs),key=lambda n:int(n.split('_')[-1]));assert len(episodes)==24
 rows=[]
 for r in runs:
  v=json.loads((OUT/f"{r['episode']}_{r['condition']}.json").read_text());tr=v['trace'];row={k:z for k,z in v.items() if k!='trace'};row['safe_lift']=r['lift_success'] and r['loss']<1
  assert r['finite'];assert len(tr)==r['ramp_steps']+60;assert abs(sum(r['phase_loss'].values())-r['loss'])<1e-8
  for phase in ['full','ramp_hold','hold','lift']:
   tt=[t for t in tr if phase=='full' or (phase=='ramp_hold' and t['phase']!='lift') or t['phase']==phase]
   x=np.array([t['eef_pos'] for t in tt]);e=np.array([t['egg_pos'] for t in tt]);ap=np.array([t['aperture'] for t in tt]);row[phase]=measures(x,e,ap,.05)
  hold=[t for t in tr if t['phase']=='hold'];row['health_before_hold']=hold[0]['health']+hold[0]['loss_increment'];row['computed_damage_hold']=sum(t['damage_potential_increment'] for t in hold)
  rows.append(row)
 (OUT/'controlled_features.json').write_text(json.dumps(rows,indent=2))
 conditions=list(dict.fromkeys(r['condition'] for r in rows));rng=np.random.default_rng(2832026);boot=rng.integers(24,size=(2000,24));bycond={}
 for c in conditions:
  rr=sorted([r for r in rows if r['condition']==c],key=lambda r:episodes.index(r['episode']));assert len(rr)==24
  loss=np.array([r['loss'] for r in rr]);bycond[c]={'n':24,'lift':sum(r['lift_success'] for r in rr),'benchmark_success':sum(r['benchmark_height_success'] for r in rr),'damaged':int(sum(loss>=1)),'safe_lift':sum(r['safe_lift'] for r in rr),'drop_proxy':sum(r['drop_proxy'] for r in rr),'mean_loss':float(loss.mean()),'mean_loss_ci95':interval(loss[boot].mean(1)),'median_loss':float(np.median(loss)),'phase_loss_mean':{p:float(np.mean([r['phase_loss'][p] for r in rr])) for p in ['ramp','hold','lift']},'hold_saturated_start':sum(r['health_before_hold']<=0 for r in rr),'median_hold_jerk':float(np.median([r['hold']['jerk'] for r in rr])),'median_full_jerk':float(np.median([r['full']['jerk'] for r in rr])),'median_hold_closing':float(np.median([r['hold']['closing'] for r in rr])),'alt_damaged':sum(r['alt_loss']>=1 for r in rr)}
  for key in ['lift','damaged','safe_lift']:bycond[c][key+'_wilson95']=wilson(bycond[c][key],24)
 comparisons={}
 def paired(name,a,b):
  aa={r['episode']:r for r in rows if r['condition']==a};bb={r['episode']:r for r in rows if r['condition']==b};out={}
  for metric in ['loss','safe_lift','lift_success']:
   diff=np.array([float(aa[e][metric])-float(bb[e][metric]) for e in episodes]);out[metric]={'a_minus_b':float(diff.mean()),'ci95':interval(diff[boot].mean(1))}
  comparisons[name]=out
 for target in [.024,.020,0.]:paired(f'fast_minus_slow_target_{target:.3f}',f't{target:.3f}_r0.040',f't{target:.3f}_r0.010')
 for rate in [.010,.040]:paired(f'full_minus_moderate_rate_{rate:.3f}',f't0.000_r{rate:.3f}',f't0.020_r{rate:.3f}')
 assessments={}
 for scope in ['successful_lifts','all_runs']:
  rr=[r for r in rows if scope=='all_runs' or r['lift_success']];groups=[[r for r in rr if r['episode']==e] for e in episodes];assessments[scope]={}
  for phase in ['ramp_hold','hold','full']:
   assessments[scope][phase]={}
   for feature in CORE+EXT:
    valid=[r for r in rr if r[phase][feature] is not None];x=[r[phase][feature] for r in valid];y=[r['loss'] for r in valid];au=auc(x,np.array(y)>=1);rhos=[];avals=[];perstart=[]
    for gg in groups:
     gg=[r for r in gg if r[phase][feature] is not None];a=auc([r[phase][feature] for r in gg],[r['loss']>=1 for r in gg])
     if a is not None:perstart.append(a)
    # 2,000 whole-start cluster bootstrap replicates.
    with warnings.catch_warnings():
     warnings.simplefilter('ignore')
     for ids in boot:
      sample=[r for i in ids for r in groups[i] if r[phase][feature] is not None]
      if not sample:continue
      xx=[r[phase][feature] for r in sample];yy=[r['loss'] for r in sample];rho=spearmanr(xx,yy).statistic;a=auc(xx,np.array(yy)>=1)
      if np.isfinite(rho):rhos.append(rho)
      if a is not None:avals.append(a)
     rho=float(spearmanr(x,y).statistic) if len(x)>3 and np.ptp(x)>0 and np.ptp(y)>0 else None
    assessments[scope][phase][feature]={'n':len(valid),'rho':rho,'rho_cluster_ci95':interval(rhos),'auc':au,'auc_cluster_ci95':interval(avals),'macro_within_start_auc':float(np.mean(perstart)) if perstart else None,'informative_starts':len(perstart)}
 sensitivities={str(c):{cond:sum(r['loss']>=c for r in rows if r['condition']==cond) for cond in conditions} for c in [.1,1,5]}
 out={'n_runs':len(rows),'n_starts':24,'runtime_s':summary['runtime_s'],'conditions':bycond,'paired_comparisons':comparisons,'metric_assessments':assessments,'threshold_sensitivity':sensitivities,'pilot_overlap_starts':len(set(episodes)&{f'demo_{n}' for n in range(0,60,5)}),'start_health_below99':sum(r['recorded_start_health']<99 for r in rows)//7}
 (OUT/'controlled_analysis.json').write_text(json.dumps(out,indent=2));print(json.dumps({'conditions':bycond,'comparisons':comparisons},indent=2))
 os.environ['MPLCONFIGDIR']=str(ROOT/'results/mpl')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');xx=np.arange(7);labels=['24mm\nslow','24mm\nfast','20mm\nslow','20mm\nfast','0mm\nslow','0mm\nfast','Open']
 for off,key,label,c in [(-.25,'lift','Lift','#547e94'),(0,'damaged','Damage ≥1','#c66b46'),(.25,'safe_lift','Lift, loss <1','#4a9272')]:axes[0].bar(xx+off,[bycond[k][key] for k in conditions],width=.25,label=label,color=c)
 axes[0].set(xticks=xx,xticklabels=labels,ylim=(0,27),ylabel='Runs / 24 matched starts',title='Usefulness and damage');axes[0].legend(fontsize=8)
 for c,label in zip(conditions,labels):
  rr=[r for r in rows if r['condition']==c and r['lift_success']];axes[1].scatter([r['hold']['jerk'] for r in rr],[r['loss'] for r in rr],s=20,alpha=.7,label=label.replace('\n',' '))
 axes[1].set(xlabel='95th-percentile jerk during fixed 1 s hold (m/s³)',ylabel='Total loss',title='Successful lifts: hold jerk vs total damage');axes[1].legend(fontsize=7,ncol=2)
 fig.savefig(OUT/'controlled_results.png',dpi=180)
if __name__=='__main__':main()
