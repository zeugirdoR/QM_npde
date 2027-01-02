"""Regenerate the paired plots from the frozen K48 source-level distances."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
rows = json.loads((here / 'K48/scores.json').read_text())['rows']
mpl.rcParams.update({'font.size': 9, 'text.color': '#183548', 'axes.labelcolor': '#183548',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#55717E', 'xtick.color': '#405868', 'ytick.color': '#405868'})
groups = [('none', 'No edge', 'o', '#006d68'), ('0-1', 'Edge 0–1', '^', '#a3431a'),
          ('1-2', 'Edge 1–2', 's', '#3859a0')]
fig, panels = plt.subplots(1, 2, figsize=(7.0, 3.43))
fig.subplots_adjust(left=.083, right=.969, bottom=.265, top=.87, wspace=.32)
specs = [('individual', 'pooled', 'Individual fit', 'Pooled fit', 100, 40, 'A    Initial fit'),
         ('bayes', 'quantum', 'Bayesian average', 'Projected Kingston', 8, 8, 'B    Final estimate')]
for ax, (x, y, xl, yl, xmax, ymax, name) in zip(panels, specs, strict=True):
    ax.set(xlim=(0, xmax), ylim=(0, ymax), xlabel=xl, ylabel=yl,
           xticks=[i*xmax/5 for i in range(6)] if xmax == 100 else range(0, 9, 2),
           yticks=[i*ymax/4 for i in range(5)])
    ax.set_title(name, loc='left', fontsize=10.2, fontweight='bold', pad=8)
    ax.fill_between([0, ymax, xmax], [0, ymax, ymax], 0, color='#e8f5f1', zorder=0)
    ax.plot([0, ymax], [0, ymax], '--', color='#6e8190', lw=1.1, zorder=1)
    ax.grid(True, color='#cbd9de', linewidth=.45, zorder=1)
    ax.tick_params(length=2.5, labelsize=8)
    for key, label, mk, color in groups:
        subset = [row for row in rows if row['edge'] == key]
        assert len(subset) == 16
        ax.scatter([r[x]*1000 for r in subset], [r[y]*1000 for r in subset],
                   marker=mk, c=color, edgecolors='white', linewidths=.55, s=29, zorder=3)
handles = [Line2D([], [], color=c, linestyle='none', marker=m, markersize=5.5, label=lab)
           for _, lab, m, c in groups]
handles.append(Line2D([], [], color='#6e8190', lw=1.1, ls='--', label='Equal distance'))
fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8.5, frameon=False,
           handlelength=1.5, columnspacing=1.9, handletextpad=.45, borderaxespad=.35)
fig.savefig(here.parents[1] / 'paper/adaptive_pairs.pdf',
            metadata={'CreationDate': None, 'ModDate': None, 'Title': 'K48 paired Hellinger distances'})
