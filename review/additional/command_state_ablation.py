"""Post-hoc feature ablation and analysis of two contrasting execution traces.

Invoked in an isolated output directory by reproduce_earlier.py. Predictors are
fit on the exploratory training set; validation outcomes are used only to score
them. The comparison itself was selected after the validation outcomes were known.
"""
from pathlib import Path
import os, json, hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(OUT/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARM=['jerk','acceleration','speed','distance','duration']
CMD=['target','rate']
STATE=['aperture_min','gap_mean','gap_integral','closing']
LOAD=['qs_peak','qs_integral','impact_peak']
SPECS={'commands':CMD,'commands_arm':CMD+ARM,
       'commands_arm_state':CMD+ARM+STATE,
       'commands_arm_state_load':CMD+ARM+STATE+LOAD}

def read(path): return json.loads(path.read_text())
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def xrows(rows, keys): return np.asarray([[r[k] for k in keys] for r in rows],float)
def ridge_predict(train, test, keys):
    X=xrows(train,keys); V=xrows(test,keys)
    y=np.asarray([r['phase_loss'] for r in train])
    mu=X.mean(0); sd=X.std(0);sd[sd<1e-10]=1
    A=np.c_[np.ones(len(X)),(X-mu)/sd]
    B=np.c_[np.ones(len(V)),(V-mu)/sd]
    P=np.eye(A.shape[1]);P[0,0]=0
    # alpha=1. Intercept unpenalized; matches original analysis.
    beta=np.linalg.lstsq(np.r_[A,P],np.r_[y,np.zeros(A.shape[1])],rcond=None)[0]
    prediction=np.einsum('ni,i->n',B,beta)
    assert np.isfinite(prediction).all()
    return np.clip(prediction,0,100)

def intervals(rows,preds,seed):
    episodes=sorted({r['episode'] for r in rows})
    y=np.array([r['phase_loss'] for r in rows])
    errors={k:np.array([abs(v-y)[[r['episode']==e for r in rows]].mean() for e in episodes]) for k,v in preds.items()}
    ix=np.random.default_rng(seed).integers(len(episodes),size=(2000,len(episodes)))
    comparisons={}
    for base,other in [('commands_arm','commands_arm_state'),('commands','commands_arm'),('command_baseline','commands_arm_state'),('command_baseline','commands_arm_state_load')]:
        delta=errors[base]-errors[other]
        comparisons[f'{base}_minus_{other}']={'mae_reduction':float(delta.mean()),'conditional_cluster_ci95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
    return {'n_runs':len(rows),'n_starts':len(episodes),'positive_runs':sum(r['phase_loss']>=1 for r in rows),'mae':{k:float(v.mean()) for k,v in errors.items()},'paired_comparisons':comparisons,'bootstrap_draws':2000,'bootstrap_seed':seed}

def main():
    inputs=[ROOT/'VALIDATION_PROTOCOL.md',ROOT/'results/gripper_loading/features.json',ROOT/'results/gripper_loading/analysis.json',ROOT/'results/validation_study/features.json',ROOT/'results/validation_study/analysis.json']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in inputs}
    train=[r for r in read(inputs[1]) if r['phase']=='ramp_hold']
    test=[r for r in read(inputs[3]) if r['phase']=='ramp_hold']
    assert len(train)==168 and len(test)==96
    assert len({r['episode'] for r in train})==24 and len({r['episode'] for r in test})==12
    assert not {r['episode'] for r in train}&{r['episode'] for r in test}
    pred={k:ridge_predict(train,test,keys) for k,keys in SPECS.items()}
    pred['command_baseline']=np.array([np.interp(r['target'],[0,.020,.024],[np.mean([v['phase_loss'] for v in train if v['target']==t and v['rate']==r['rate']]) for t in [0,.020,.024]]) for r in test])
    # Verify that this split of the old feature bundle is numerically faithful.
    frozen_pred=read(ROOT/'results/validation_study/severity_predictions.json')
    max_original_difference=float(np.max(abs(pred['commands_arm_state']-frozen_pred['arm_gripper'])))
    assert max_original_difference<1e-8
    cv={k:np.zeros(len(train)) for k in SPECS}
    for e in sorted({r['episode'] for r in train}):
        mask=np.array([r['episode']==e for r in train]); tr=[r for r in train if r['episode']!=e];te=[r for r in train if r['episode']==e]
        for k,keys in SPECS.items(): cv[k][mask]=ridge_predict(tr,te,keys)
    cv['command_baseline']=np.array([np.mean([s['phase_loss'] for s in train if s['condition']==r['condition'] and s['episode']!=r['episode']]) for r in train])
    results={'analysis_status':'Post-hoc exploratory feature ablation; validation outcomes were already known when comparison was selected.',
        'outcome':'Ramp-plus-hold continuous health loss, original convention',
        'specification':{'ridge_alpha':1,'standardization':'training rows only','intercept_penalized':False,'prediction_clip':[0,100],'feature_sets':SPECS},
        'validation':{},'original_leave_one_start_out':intervals(train,cv,2831203),
        'original_command_residual_results':{k:v for k,v in read(inputs[2])['grouped_cv']['all'].items() if k in ['command_cell_mean','command_plus_gripper','command_plus_loading']},
        'verification':{'sha256_inputs':hashes,'original_bundled_prediction_max_absolute_difference':max_original_difference,'new_simulator_runs':0},
        'limits':['Both numerical commands and measured gripper state are available to augmented predictors. Gap features use command values and are not sensor-only.',
          'A linear target/rate regression is a weaker representation of command context than the condition-mean/interpolation baseline.',
          'Bootstrap intervals resample whole starting states conditional on already fitted predictions. They do not include retraining uncertainty.',
          'No causal attribution, early-warning claim, or generalization to other tasks/controllers follows from this ablation.']}
    for idx,(label,targets) in enumerate([('all',None),('known',[.020,.024]),('new',[.018,.022])]):
        mask=np.array([targets is None or r['target'] in targets for r in test]); rr=[r for r,m in zip(test,mask) if m]
        results['validation'][label]=intervals(rr,{k:v[mask] for k,v in pred.items()},2831204+idx)
    trace_summary={}
    fig,axs=plt.subplots(3,1,figsize=(6.5,5.0),sharex=True,layout='constrained')
    colors={'demo_58':'#2375A5','demo_28':'#B65338'}
    for episode in ['demo_58','demo_28']:
        d=read(ROOT/'results/validation_study'/f'{episode}_t0.018_r0.040.json')
        tr=[t for t in d['trace'] if t['phase']!='lift'];tt=np.array([t['time'] for t in tr]);gap=np.maximum([t['aperture']-2*t['finger_target'] for t in tr],0)*1000
        q=np.array([t['qs'] for t in tr]);loss=100-np.array([t['health'] for t in tr]);col=colors[episode]
        label=f"{episode.replace('_',' ')} ({'no phase damage' if loss[-1]<1 else 'damaged'})"
        for ax,y in zip(axs,[gap,q,loss]): ax.plot(tt,y,color=col,lw=1.7,label=label)
        phase_stats={}
        for phase in ['ramp_hold','hold']:
            rows=tr if phase=='ramp_hold' else [t for t in tr if t['phase']=='hold']
            phase_stats[phase]={'n_steps':len(rows),'duration_s':len(rows)*.05,'mean_gap_mm':float(np.mean([max(t['aperture']-2*t['finger_target'],0)*1000 for t in rows])),
                'loss':float(sum(t['loss_increment'] for t in rows)),'peak_qs':float(max(t['qs'] for t in rows))}
        trace_summary[episode]={'ramp_steps':d['ramp_steps'],'target':d['target'],'rate':d['rate'],'phase_statistics':phase_stats,'full_run_lift_success':d['lift_success']}
    for ax in axs:
        ax.axvspan(.55,1.55,color='#E2E7EC',alpha=.55,zorder=-1)
        ax.axvline(.55,color='#777777',lw=.8,ls=':')
        ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('Aperture\ndiscrepancy (mm)');axs[1].set_ylabel('Quasi-static\nload term (N)');axs[2].set_ylabel('Cumulative\nhealth loss')
    axs[0].legend(loc='lower right',fontsize=8,frameon=False)
    axs[0].text(.25,1.04,'Closing ramp',ha='center',transform=axs[0].get_xaxis_transform(),fontsize=9)
    axs[0].text(1.05,1.04,'Fixed hold',ha='center',transform=axs[0].get_xaxis_transform(),fontsize=9)
    axs[1].axhline(15,color='#444444',ls='--',lw=.7)
    axs[1].text(.04,15.3,'Q = 15 (zero-impact threshold)',fontsize=7,color='#444444')
    axs[2].set(xlabel='Time after command onset (s)',xlim=(0,1.56))
    fig.savefig(OUT/'fast18_counterexample.pdf');fig.savefig(OUT/'fast18_counterexample.png',dpi=220)
    results['discordant_pair']=trace_summary
    for p in inputs: assert digest(p)==hashes[str(p.relative_to(ROOT))]
    (OUT/'command_state_ablation.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    (OUT/'ablation_predictions.json').write_text(json.dumps({'validation_rows':[{'episode':r['episode'],'condition':r['condition'],'phase_loss':r['phase_loss']} for r in test],'predictions':{k:v.tolist() for k,v in pred.items()}},indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
