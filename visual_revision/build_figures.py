"""Paper figures generated from recorded artifacts; no simulated or invented results."""
from pathlib import Path
import os,json
import numpy as np
SOURCE=Path(__file__).resolve().parent;ROOT=SOURCE.parent;OUT=ROOT/'outputs/figures';PAPER=OUT;OUT.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
COL={'jerk':'#7B8794','gap_mean':'#147D92','command':'#B8781D','damage':'#B6473E'}
def save(fig,name):
 fig.savefig(PAPER/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight');plt.close(fig)
# Keep the task figure consistent with its dedicated generator.
import runpy
if (SOURCE/'task_approach.png').exists():
 runpy.run_path(str(SOURCE/'build_teaser.py'), run_name='__main__')
else:
 print('Skipping optional task montage: run render_task.py after downloading licensed source assets.')
# Primary ranking and every command cell, with frozen start-cluster intervals.
a=json.loads((ROOT/'results/validation_study/analysis.json').read_text())
fig,(left,right)=plt.subplots(1,2,figsize=(9,3.7),gridspec_kw={'width_ratios':[1,1.3]},layout='constrained')
r=a['ranking']['all'];keys=['command','gap_mean','jerk'];names=['Command tightness','Gripper discrepancy','Arm jerk']
for y,k in enumerate(keys):
 v=r['auc'][k];lo,hi=r['ci95'][k];left.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=7,capsize=3,lw=2,color=COL[k]);left.text(1.015,y,f'{v:.3f}',va='center',fontsize=10,color=COL[k])
left.set(yticks=range(3),yticklabels=names,xlim=(0,1.08),ylim=(2.75,-.75),xlabel='Damage discrimination (AUC)');left.axvline(.5,color='#BAC2C8',lw=1,ls='--');left.set_xticks([0,.5,1]);left.set_title('a  Across all commands',loc='left',fontweight='bold');left.text(.02,-.27,'96 executions · 12 starts · 23 damaged\nPoints: AUC. Lines: 95% start-bootstrap intervals.',transform=left.transAxes,fontsize=8.8,color='#44515A',va='top')
left.spines['left'].set_visible(False);left.tick_params(axis='y',length=0);left.grid(axis='x',color='#E8ECEF',lw=.7)
conditions=[f't{t:.3f}_r{r:.3f}' for t in [.024,.022,.020,.018] for r in [.01,.04]]
labels=[]
for y,c in enumerate(conditions):
 d=a['cells'][c];target,rate=map(lambda s:float(s[1:]),c.split('_'));labels.append(f'{target*1000:.0f} mm / {rate*1000:.0f} mm/s')
 right.text(1.09,y,f"{d['positive']}/12",va='center',fontsize=9,color='#44515A',clip_on=False)
 if d['positive'] in [0,12]:right.text(.53,y,'No damaged runs',color='#929BA2',fontsize=8.5,va='center');continue
 x1=d['auc']['jerk'];x2=d['auc']['gap_mean'];right.plot([x1,x2],[y,y],color='#CED5DA',lw=2,zorder=1);right.scatter(x1,y,c=COL['jerk'],marker='x',s=40,zorder=3);right.scatter(x2,y,c=COL['gap_mean'],s=36,zorder=3)
right.axhspan(6.55,7.45,color='#FFF1EA',zorder=0);right.axvline(.5,color='#BAC2C8',lw=1,ls='--');right.set(yticks=range(8),yticklabels=labels,xlim=(0,1.04),ylim=(7.6,-.7),xlabel='Within-command AUC');right.set_xticks([0,.5,1]);right.set_title('b  Within each command',loc='left',fontweight='bold');right.text(1.09,-.6,'Loss ≥1',fontsize=8.5,ha='left',va='bottom',clip_on=False);right.spines['left'].set_visible(False);right.tick_params(axis='y',length=0);right.grid(axis='x',color='#E8ECEF',lw=.7)
right.scatter([],[],c=COL['gap_mean'],label='Discrepancy',s=35);right.scatter([],[],c=COL['jerk'],label='Jerk',marker='x',s=40);right.legend(loc='upper center',bbox_to_anchor=(.53,-.22),ncol=2,frameon=False,fontsize=9)
save(fig,'validation_ranking')
# Paired traces: less chart ink, direct condition labels, damage as the final outcome.
fig,axs=plt.subplots(3,1,figsize=(7.4,4.0),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1,1,1]})
for ep,color,label in [('demo_58',COL['gap_mean'],'No phase damage'),('demo_28',COL['damage'],'16.8 health points lost')]:
 d=json.loads((ROOT/'results/validation_study'/f'{ep}_t0.018_r0.040.json').read_text());tr=[r for r in d['trace'] if r['phase']!='lift'];tt=np.array([r['time'] for r in tr]);ys=[np.maximum([r['aperture']-2*r['finger_target'] for r in tr],0)*1000,np.array([r['qs'] for r in tr]),100-np.array([r['health'] for r in tr])]
 for ax,y in zip(axs,ys):ax.plot(tt,y,color=color,lw=2,label=label)
for ax in axs:
 ax.axvspan(.55,1.55,color='#EFF3F6',zorder=0);ax.axvline(.55,color='#99A5AD',lw=.8,ls=':');ax.grid(axis='y',color='#E4E9ED',lw=.6);ax.set_xlim(0,1.57)
axs[0].set_ylabel('Opening gap\n(mm)');axs[1].set_ylabel('Loading term\n(N)');axs[2].set_ylabel('Health lost\n(points)');axs[2].set_xlabel('Time from closure command (s)');axs[0].legend(loc='upper left',bbox_to_anchor=(0,1.64),frameon=False,ncol=2,fontsize=9)
axs[0].text(.27,1.07,'Closing ramp',transform=axs[0].get_xaxis_transform(),ha='center',fontsize=9);axs[0].text(1.05,1.07,'Fixed one-second hold',transform=axs[0].get_xaxis_transform(),ha='center',fontsize=9)
axs[1].axhline(15,color='#8D969C',ls='--',lw=.8);axs[1].text(.02,15.45,'Zero-impact damage threshold',fontsize=7.5,color='#6A747D');axs[2].set_ylim(-.8,19)
save(fig,'refined_counterexample')
# Recorded phase coverage: one scale and explicit command boundary wording.
r=json.loads((ROOT/'results/main_study/phase_analysis.json').read_text());keys=['approach','grasp','lift'];labels=['Before closure command','Closure to height','After height'];loss=np.array([r[k]['total_loss'] for k in keys]);share=100*loss/loss.sum()
fig,(ax,b)=plt.subplots(1,2,figsize=(9,2.35),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
colors=['#B8781D','#147D92','#8B98A3'];ax.barh(range(3),share,color=colors,height=.5);ax.set(yticks=range(3),yticklabels=labels,xlim=(0,80),ylim=(2.5,-.7),xlabel='Share of total recorded health loss (%)');ax.set_title('a  Most loss precedes the closure command',loc='left',fontweight='bold');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
for i,v in enumerate(share):ax.text(v+1.3,i,f'{v:.1f}%',va='center',weight='bold',fontsize=10)
vals=np.array([r[k]['correlations']['all']['jerk']['rho'] for k in keys]);ci=np.array([r[k]['correlations']['all']['jerk']['ci95'] for k in keys]);b.errorbar(vals,np.arange(3),xerr=[vals-ci[:,0],ci[:,1]-vals],fmt='o',color=COL['jerk'],capsize=3,ms=6);b.set(yticks=range(3),yticklabels=['','',''],xlim=(-.3,.8),ylim=(2.5,-.7),xlabel='Raw jerk–damage rank correlation');b.axvline(0,color='#BEC6CD',ls='--',lw=.8);b.spines['left'].set_visible(False);b.tick_params(axis='y',length=0);b.set_title('b  Association also depends on phase',loc='left',fontweight='bold');b.grid(axis='x',color='#E8ECEF',lw=.6)
save(fig,'refined_coverage')
print('Created task_overview, validation_ranking, refined_counterexample, refined_coverage')
