"""Publication-sized plots from saved analysis artifacts. No new experiments."""
from pathlib import Path
import json
import os
ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/figures'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from matplotlib import font_manager
for font in ['/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf']:
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
FONT = 'Arial' if any(f.name == 'Arial' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family': FONT, 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'xtick.labelsize': 8,
    'ytick.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'axes.linewidth': .6, 'lines.linewidth': 1.5,
    'savefig.facecolor': 'white'})
C = {'gap_mean': '#167D9A', 'jerk': '#78818C', 'command': '#B67A26', 'damage': '#B6413E'}
def read(p): return json.loads((ROOT / p).read_text())
def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight', pad_inches=.035)
    fig.savefig(OUT / (name + '.png'), dpi=210, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)
def horizontal(ax):
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#E6E9EC', linewidth=.6)
    ax.set_axisbelow(True)

# Shared rows keep the coverage and association panels directly comparable.
p = read('results/main_study/phase_analysis.json')
keys = ['approach', 'grasp', 'lift']
loss = np.array([p[k]['total_loss'] for k in keys]); share = loss / loss.sum() * 100
fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.72), gridspec_kw={'width_ratios': [1.1, 1]})
fig.subplots_adjust(left=.24, right=.98, top=.79, bottom=.26, wspace=.32)
a, b = axes
a.barh(range(3), share, height=.47, color=[C['command'], '#AEB6BD', '#AEB6BD'])
a.set(yticks=range(3), yticklabels=['Before closure', 'Closure to height', 'After height'], xlim=(0, 77), ylim=(2.55, -.55), xlabel='Share of total recorded loss (%)', xticks=[0, 20, 40, 60])
for i, s in enumerate(share): a.text(s+1.2, i, f'{s:.1f}', va='center', fontsize=9)
a.set_title('(a) Temporal coverage', loc='left', pad=10)
rho = np.array([p[k]['correlations']['all']['jerk']['rho'] for k in keys])
ci = np.array([p[k]['correlations']['all']['jerk']['ci95'] for k in keys])
b.errorbar(rho, range(3), xerr=[rho-ci[:, 0], ci[:, 1]-rho], fmt='o', ms=4, capsize=2, color=C['jerk'])
b.set(yticks=range(3), yticklabels=[], xlim=(-.3, .8), ylim=(2.55, -.55), xlabel='Spearman correlation', xticks=[-.2, 0, .2, .4, .6, .8])
b.set_title('(b) Jerk vs. damage', loc='left', pad=10)
b.axvline(0, color='#8C959D', ls='--', lw=.7)
for ax in axes: horizontal(ax)
save(fig, 'refined_coverage')

# Only mixed-outcome cells have an AUC. The three excluded cells are in the caption.
v = read('results/validation_study/analysis.json')
fig = plt.figure(figsize=(6.5, 2.32))
a = fig.add_axes([.24, .29, .25, .52]); b = fig.add_axes([.69, .29, .25, .52])
for y, k in enumerate(['command', 'gap_mean', 'jerk']):
    val = v['ranking']['all']['auc'][k]; lo, hi = v['ranking']['all']['ci95'][k]
    a.errorbar(val, y, xerr=[[val-lo], [hi-val]], fmt='o', color=C[k], ms=4.5, capsize=2)
    a.text(val, y-.23, f'{val:.3f}', ha='center', va='bottom', color=C[k], fontsize=8)
a.set(yticks=range(3), yticklabels=['Command tightness', 'Gripper discrepancy', 'Arm jerk'], xlim=(0, 1.03), ylim=(2.55, -.65), xticks=[0, .5, 1], xlabel='AUC')
a.set_title('(a) All commands', loc='left', pad=14)
cells = [(k, d) for k, d in v['cells'].items() if 0 < d['positive'] < d['n']]
cells.sort(key=lambda pair: (-float(pair[0].split('_')[0][1:]), float(pair[0].split('_')[1][1:])))
labels = []
for y, (k, d) in enumerate(cells):
    t, rate = [float(x[1:])*1000 for x in k.split('_')]
    labels.append(f'{t:.0f} mm, {rate:.0f} mm/s')
    x1, x2 = d['auc']['jerk'], d['auc']['gap_mean']
    b.plot([x1, x2], [y, y], color='#C9CFD4', lw=1)
    b.scatter(x1, y, marker='x', s=25, color=C['jerk'], zorder=3)
    b.scatter(x2, y, s=24, color=C['gap_mean'], zorder=3)
    b.text(1.09, y, f"{d['positive']}/12", va='center', fontsize=8, clip_on=False)
b.axhspan(3.55, 4.45, color='#F9EDE8', zorder=-1)
b.set(yticks=range(len(cells)), yticklabels=labels, xlim=(0, 1.04), ylim=(4.65, -.65), xticks=[0, .5, 1], xlabel='AUC')
b.set_title('(b) Identical commands', loc='left', pad=14)
b.text(-.08, 1.02, 'Target, rate', transform=b.transAxes, ha='right', fontsize=7.5)
b.text(1.05, 1.02, 'Damaged', transform=b.transAxes, fontsize=7.5)
for ax in [a, b]:
    horizontal(ax); ax.axvline(.5, color='#8C959D', ls='--', lw=.7)
fig.text(.24, .04, '96 executions, 12 starts', fontsize=8, color='#555555')
b.scatter([], [], color=C['gap_mean'], s=23, label='Discrepancy')
b.scatter([], [], color=C['jerk'], marker='x', s=25, label='Jerk')
b.legend(loc='upper center', bbox_to_anchor=(.4, -.32), ncol=2, frameon=False, fontsize=8, handletextpad=.3, columnspacing=.8)
save(fig, 'validation_ranking')

# Aligned time axes show the counterexample without a large floating legend.
fig, axes = plt.subplots(3, 1, figsize=(6.5, 2.75), sharex=True)
fig.subplots_adjust(left=.14, right=.98, bottom=.17, top=.84, hspace=.16)
for ep, color, style in [('demo_58', C['gap_mean'], '-'), ('demo_28', C['damage'], '--')]:
    d = read(f'results/validation_study/{ep}_t0.018_r0.040.json')
    tr = [r for r in d['trace'] if r['phase'] != 'lift']
    tt = np.array([r['time'] for r in tr])
    ys = [np.maximum([r['aperture']-2*r['finger_target'] for r in tr], 0)*1000,
          [r['qs'] for r in tr], 100-np.array([r['health'] for r in tr])]
    for ax, yy in zip(axes, ys): ax.plot(tt, yy, color=color, ls=style)
for ax, label in zip(axes, ['Discrepancy\n(mm)', 'Loading\nterm', 'Health loss\n(points)']):
    ax.set_ylabel(label, fontsize=8)
    ax.axvspan(.55, 1.55, color='#F2F4F5', zorder=-2)
    ax.axvline(.55, color='#9AA2A9', lw=.6, ls=':')
    ax.set_xlim(0, 1.57)
    ax.grid(axis='y', color='#E6E9EC', lw=.5)
axes[0].text(.25, 1.09, 'Closure ramp', transform=axes[0].get_xaxis_transform(), ha='center', fontsize=8)
axes[0].text(1.04, 1.09, 'Fixed hold', transform=axes[0].get_xaxis_transform(), ha='center', fontsize=8)
axes[1].axhline(15, color='#8D969C', ls=':', lw=.8)
axes[1].text(.01, 15.6, 'Threshold at zero impact', fontsize=7, color='#616971')
axes[2].set(ylim=(-1, 19), xlabel='Time from closure command (s)')
fig.text(.14, .96, 'Execution A: no phase loss', color=C['gap_mean'], fontsize=9)
fig.text(.57, .96, 'Execution B: 16.8-point loss', color=C['damage'], fontsize=9)
save(fig, 'refined_counterexample')

# Gain sweep grouped into measured response and downstream outcome.
g = read('overnight_2026-12-03/gain_diagnostics.json')['gains']
study = read('overnight_2026-12-03/analysis.json')
fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.86))
fig.subplots_adjust(left=.055, right=.985, bottom=.30, top=.81, wspace=.50)
values = [[g[k][metric] for k in ['0.5', '1.0', '2.0']] for metric in ['mean_gap_mm', 'mean_qs_peak', 'mean_phase_loss']]
values.append([study['scopes'][k]['models']['trees_command_gripper']['mae'] for k in ['center_gain_0.5', 'center_gain_1', 'center_gain_2']])
titles = ['Discrepancy (mm)', 'Peak loading', 'Health loss (points)', 'MAE (health points)']
for ax, yy, title, color, ymax in zip(axes, values, titles, [C['gap_mean'], C['command'], C['damage'], C['damage']], [17, 36, 115, 115]):
    ax.plot(range(3), yy, '-o', ms=4, color=color)
    ax.plot(1, yy[1], 'o', ms=5, markerfacecolor='white', markeredgecolor=color, markeredgewidth=1.1)
    for x, val in enumerate(yy): ax.annotate(f'{val:.1f}', (x, val), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8)
    ax.set(xticks=[0,1,2], xticklabels=['0.5', '1\ndefault', '2'], xlim=(-.2, 2.2), xlabel='')
    ax.set_title(title, loc='center', pad=10, fontsize=9)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0,5,10,15] if ymax==17 else ([0,15,30] if ymax==36 else [0,50,100]))
    ax.grid(axis='y', color='#E6E9EC', lw=.5)
    ax.tick_params(axis='y', labelsize=8)
fig.text(.52,.025,'Gripper actuator gain multiplier',ha='center',fontsize=9)
save(fig, 'gain_response')

if all((SOURCE / f'task_{stage}.png').exists() for stage in ['approach', 'grasp', 'lift']):
    # Recorded states rerendered at native 1280 x 960 resolution.
    import matplotlib.image as mpimg
    from matplotlib.patches import Rectangle
    fig=plt.figure(figsize=(6.5,1.70),facecolor='white')
    for i,(stage,label) in enumerate([('approach','Approach'),('grasp','Close'),('lift','Lift')]):
        left=.005+i*.184
        ax=fig.add_axes([left,.32,.176,.65]);ax.imshow(mpimg.imread(SOURCE/f'task_{stage}.png'));ax.axis('off')
        fig.add_artist(Rectangle((left,.22),.176,.13,transform=fig.transFigure,color='#F0F1F2',lw=0))
        fig.text(left+.088,.285,label,ha='center',va='center',fontsize=8)
    fig.text(.275,.055,'(a) Grasp-and-lift sequence',ha='center',fontsize=9)
    ax=fig.add_axes([.615,.23,.38,.70]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.5,.94,'320/320 successful lifts',ha='center',fontsize=9)
    frac=97/320
    ax.barh(.62,frac,height=.23,color=C['gap_mean']);ax.barh(.62,1-frac,left=frac,height=.23,color='#B87862')
    ax.text(frac/2,.62,'30.3%',ha='center',va='center',color='white',fontsize=8)
    ax.text((1+frac)/2,.62,'69.7%',ha='center',va='center',color='white',fontsize=8)
    ax.text(.0,.26,'97 runs\nLoss <1 point',ha='left',fontsize=8,linespacing=1.4)
    ax.text(1,.26,'223 runs\nLoss ≥1 point',ha='right',fontsize=8,linespacing=1.4)
    fig.text(.805,.055,'(b) Damage among successful lifts',ha='center',fontsize=9)
    save(fig,'task_overview')
    
else:
    print('Skipped task montage: source dataset images are not redistributed. See README optional renderer.')

(OUT / 'provenance.json').write_text(json.dumps({
    'coverage': 'results/main_study/phase_analysis.json',
    'ranking': 'results/validation_study/analysis.json',
    'counterexample': ['results/validation_study/demo_58_t0.018_r0.040.json', 'results/validation_study/demo_28_t0.018_r0.040.json'],
    'task_overview': ['visual_revision/task_approach.png', 'visual_revision/task_grasp.png', 'visual_revision/task_lift.png', 'overnight_2026-12-03/analysis.json:outcomes.test'],
    'gain_response': ['overnight_2026-12-03/gain_diagnostics.json', 'overnight_2026-12-03/analysis.json'],
    'gain_uncertainty': 'Means are descriptive over 64 matched conditions from 16 starts; no independent-run error bars.',
    'ranking_exclusions': 'Three all-undamaged cells omitted from plot because AUC is undefined, disclosed in caption.'
}, indent=2)+'\n')
print('Built four numerical figures and, when source images are available, the task montage.')
