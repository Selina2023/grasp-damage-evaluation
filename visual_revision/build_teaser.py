"""Paper task sequence and compact outcome table from verified artifacts."""
from pathlib import Path
import os
import json
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'visual_revision'
PAPER = ROOT / 'outputs/figures'
PAPER.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

stats = json.loads((ROOT / 'overnight_2026-12-03/analysis.json').read_text())
meta = json.loads((OUT / 'task_image_metadata.json').read_text())
d = stats['outcomes']['test']
n, damaged = d['n'], d['full_run_damage']
assert n == 320 and damaged == 223 and d['lifts'] == 320
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                     'font.size': 10, 'text.color': '#222222'})
fig = plt.figure(figsize=(9, 2.15), facecolor='white')
# Keep the three recorded views intact and at identical scale.
left, width, gap = .005, .211, .014
for i, (stage, label) in enumerate([
        ('approach', 'Approach'), ('grasp', 'Close'), ('lift', 'Lift')]):
    x = left + i * (width + gap)
    ax = fig.add_axes([x, .225, width, .663])
    ax.imshow(mpimg.imread(OUT / f'task_{stage}.png'))
    ax.axis('off')
    fig.text(x + width / 2, .94, label, ha='center', va='center', fontsize=10)
fig.text(.335, .075, '(a) Fragile-object grasp and lift', ha='center', fontsize=10.5)

# A table gives the exact outcome counts without a dominant graphic.
ax = fig.add_axes([.714, .235, .281, .66])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')
ax.text(0, .94, 'Outcome', fontsize=9.5, va='center')
ax.text(.77, .94, 'Runs', fontsize=9.5, ha='right', va='center')
ax.text(1, .94, '%', fontsize=9.5, ha='right', va='center')
ax.plot([0, 1], [.82, .82], color='#333333', lw=.8)
for y, label, count in [(.64, 'With damage', damaged),
                         (.39, 'Without damage', n - damaged)]:
    ax.text(0, y, label, fontsize=9.3, va='center')
    ax.text(.77, y, str(count), fontsize=9.5, ha='right', va='center')
    ax.text(1, y, f'{100 * count / n:.1f}', fontsize=9.5, ha='right', va='center')
ax.plot([0, 1], [.23, .23], color='#333333', lw=.65)
ax.text(0, .075, 'All 320 runs completed the lift.', fontsize=9, va='center')
fig.text(.8545, .075, '(b) Damage among successful lifts', ha='center', fontsize=10.5)
fig.savefig(PAPER / 'task_overview.pdf', bbox_inches='tight', pad_inches=.035)
fig.savefig(OUT / 'task_overview.png', dpi=220, bbox_inches='tight', pad_inches=.035)
plt.close(fig)
(OUT / 'teaser_provenance.json').write_text(json.dumps({
    'outcomes_source': 'overnight_2026-12-03/analysis.json: outcomes.test',
    'cohort': '320 held-out controlled executions from 16 starts',
    'image_source': meta,
    'image_cohort_relationship': 'One recorded sequence illustrates the task; separate from statistical cohort.',
    'definition': 'full-run health loss >= 1 under original impact convention',
    'counts': d,
    'design': 'Three intact recorded views and a compact monochrome outcome table; panel labels below.'
}, indent=2) + '\n')
