"""The core-guard figure, rebuilt to show all three collectors that corroborate the guard episodes.

The shipped version plotted only the BMC per-core grid. But the paper's claim about these
episodes is not "a sensor went quiet" -- it is that *three independent collectors agree*: the BMC
loses exactly one slice, the operating system's own logical-CPU count drops by exactly 8
(= one slice x 4 SMT threads), and the episode sits across a reboot, which is what a GARD record
applied by hostboot at IPL requires. Only the first of those was visible.

Each panel now carries the core grid plus two strips underneath: the OS core count and the boot
signal. A reader can see the three lines of evidence coincide without taking it on trust.

Node 347's episode predates ganglia collection (both cpu_num and boottime begin later), so its
strips are drawn as "no coverage" rather than silently blank -- absence of evidence, marked as
such.

After the episode, two of the three sockets come back with a DIFFERENT map (411 from 11-16, 946
from 09-03). An earlier version classified every cell against the pre-episode configuration only,
so the new map's cores were drawn as "harvested" and the old map's as "configured but silent" --
a map change rendered as a four-core loss. Cells on a reconfigured day are now drawn as "reporting
in the new map" and "old map, replaced", and each panel title says which outcome followed.
"""
import os
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap   # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

root = Path(__file__).resolve().parent.parent
FIG = root / 'paper' / 'figures'
SCRATCH = Path(os.environ.get('FIGURE_PREVIEW_DIR', tempfile.gettempdir()))
EXPECT = 4320

BLUE, ORANGE, GREEN = '#2b6cb0', '#dd6b20', '#2f855a'
GREY, INK, PALE = '#a0aec0', '#2d3748', '#e2e8f0'
plt.rcParams.update({'font.size': 8, 'figure.dpi': 200, 'savefig.bbox': 'tight',
                     'axes.edgecolor': '#cbd5e0', 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})

# 0 harvested · 1 configured+full · 2 configured+partial · 3 configured but SILENT
# 4 reporting, not in the prior configuration (the socket came back with a different map)
# 5 prior configuration, no longer reporting because the map changed (NOT a silent core)
PURPLE, LAVENDER = '#6b46c1', '#e9d8fd'
CMAP = ListedColormap([PALE, BLUE, '#90cdf4', ORANGE, PURPLE, LAVENDER])
NORM = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5, 4.5, 5.5], CMAP.N)

EPISODES = [(347, 1, '2020-03-13', '2020-03-16', (8, 9)),
            (946, 0, '2020-08-31', '2020-09-01', (16, 17)),
            (411, 1, '2021-11-13', '2021-11-15', (12, 13))]

daily = pd.concat([pd.read_parquet(f) for f in sorted((root / 'daily').glob('daily_*.parquet'))],
                  ignore_index=True)
daily['day'] = pd.to_datetime(daily['day'], utc=True)
os_ = pd.concat([pd.read_parquet(f) for f in sorted((root / 'os_all').glob('os_*.parquet'))],
                ignore_index=True)
os_['day'] = pd.to_datetime(os_['day'], utc=True)
cov = pd.concat([pd.read_parquet(f) for f in sorted((root / 'cov_all').glob('cov_*.parquet'))],
                ignore_index=True)
cov['day'] = pd.to_datetime(cov['day'], utc=True)
# Drop no-coverage days BEFORE shifting, exactly as reboot_evidence.py does. Shifting first makes
# each day's predecessor a NaN row rather than the last day actually observed, which silently
# turns a genuine reboot into a non-event whenever it follows a coverage gap -- and node 946's
# 2020-08-30 boot is precisely such a case.
cov = cov.dropna(subset=['boot_max']).sort_values(['node', 'day'])
cov['prev'] = cov.groupby('node')['boot_max'].shift()
cov['rebooted'] = (cov.boot_ndistinct > 1) | (cov.prev.notna() & (cov.boot_max != cov.prev))

# Side by side at full text width: stacked in one column, the strip labels were unreadable.
fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.95), sharey=True,
                         gridspec_kw={'wspace': .07, 'width_ratios': [10, 8, 9]})

for ax, (n, s, d0, d1, lost) in zip(axes, EPISODES):
    lo = pd.Timestamp(d0, tz='UTC') - pd.Timedelta(days=3)
    hi = pd.Timestamp(d1, tz='UTC') + pd.Timedelta(days=3)
    g = daily[(daily.node == n) & (daily.socket == s) &
              (daily.day >= lo) & (daily.day <= hi)]
    days = sorted(g.day.unique())
    pre = g[g.day < pd.Timestamp(d0, tz='UTC')]
    conf = set(pre[pre.n > .9 * EXPECT].core.unique()) | set(lost)

    grid = np.zeros((24, len(days)), dtype=int)
    newmap_from = None
    for j, d in enumerate(days):
        gg = g[g.day == d].set_index('core')['n'].to_dict()
        # A day on which cores outside the prior configuration report is a reconfiguration: the
        # socket has a different map, so a prior-configuration core that stops reporting has been
        # replaced, not silenced. Drawing it orange would misread a map change as a larger loss.
        reconf = any(c not in conf for c, v in gg.items() if v > 0) and pd.Timestamp(d) > pd.Timestamp(d0, tz='UTC')
        if reconf and newmap_from is None:
            newmap_from = pd.Timestamp(d)
        for c in range(24):
            v = gg.get(c, 0)
            if c not in conf:
                grid[c, j] = 4 if (reconf and v > 0) else 0
            elif v == 0:
                grid[c, j] = 5 if reconf else 3
            elif v > .9 * EXPECT:
                grid[c, j] = 1
            else:
                grid[c, j] = 2

    ax.pcolormesh(np.arange(len(days) + 1), np.arange(25), grid, cmap=CMAP, norm=NORM,
                  edgecolors='white', linewidth=.3)
    # Colour must not be the only thing that distinguishes the state the figure turns on, so the
    # "configured but SILENT" cells also carry a hatch and survive greyscale printing.
    for c_, j_ in zip(*np.where(grid == 3)):
        ax.add_patch(plt.Rectangle((j_, c_), 1, 1, fill=False, hatch='////', ec='#7b341e', lw=0.0))
    ax.set_ylim(32.2, 0)                       # room for the two strips below the grid
    ax.set_yticks([x + .5 for x in (0, 8, 16, 23)] + [26.4, 30.2])
    ax.set_yticklabels([0, 8, 16, 23, 'OS CPUs', 'reboot'], fontsize=6.5)
    ax.tick_params(length=2)
    if ax is axes[0]:
        ax.set_ylabel('BMC core index', fontsize=7)

    # ---- strip 1: the OS's own logical-CPU count
    # A day on which the count changes has one row per value. Keeping one row per day dropped the
    # 120 on node 411's first and last day (2021-11-12 and 11-16), and with it the fact that the OS
    # window brackets the BMC one; such a day is now drawn split, 120 over 128.
    o = os_[(os_.node == n)].groupby('day')['value'].agg(lambda x: sorted(set(x))).to_dict()
    for j, d in enumerate(days):
        vs = o.get(pd.Timestamp(d))
        if vs is not None and len(vs) > 1:
            ax.add_patch(plt.Rectangle((j, 24.9), 1, 1.75, fc=ORANGE, ec='white', lw=.3))
            ax.add_patch(plt.Rectangle((j, 26.65), 1, 1.45, fc=BLUE, ec='white', lw=.3))
            ax.text(j + .5, 25.85, str(int(vs[0])), ha='center', va='center', fontsize=5,
                    color='white')
            continue
        v = None if vs is None else vs[0]
        if v is None:
            col, txt = '#f7fafc', '·'
        elif v == 128:
            col, txt = BLUE, ''
        else:
            col, txt = ORANGE, str(int(v))
        ax.add_patch(plt.Rectangle((j, 24.9), 1, 3.2, fc=col, ec='white', lw=.3))
        if txt:
            ax.text(j + .5, 26.5, txt, ha='center', va='center', fontsize=6,
                    color='white' if txt != '·' else GREY)

    # ---- strip 2: the independent boot signal
    cv = cov[cov.node == n].set_index('day')['rebooted'].to_dict()
    for j, d in enumerate(days):
        v = cv.get(pd.Timestamp(d))
        col = '#f7fafc' if v is None else (GREEN if v else PALE)
        ax.add_patch(plt.Rectangle((j, 28.7), 1, 3.2, fc=col, ec='white', lw=.3))
        if v:
            ax.text(j + .5, 30.3, 'boot', ha='center', va='center', fontsize=5.6,
                    color='white')

    ax.set_xlim(0, len(days))
    ax.set_xticks(np.arange(len(days)) + .5)
    ax.set_xticklabels([str(pd.Timestamp(d).date())[5:] for d in days],
                       fontsize=6, rotation=90)
    covered = any(o.get(pd.Timestamp(d)) is not None for d in days)
    after = (f'new map from {str(newmap_from.date())[5:]}' if newmap_from is not None
             else 'same map restored' + ('' if covered else ' (no OS or boot data)'))
    ax.set_title(f'{n} p{s}, {d0[:4]}: cores {lost[0]},{lost[1]} silent\n{after}', fontsize=6.6)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)

fig.legend(handles=[
    Patch(fc=PALE, ec=GREY, lw=.3, label='harvested (not configured)'),
    Patch(fc=BLUE, label='configured, fully sampled'),
    Patch(fc='#90cdf4', label='configured, partial'),
    Patch(fc=ORANGE, hatch='////', ec='#7b341e', lw=0,
          label='configured but SILENT (hatched) / OS count $\\neq$ 128'),
    Patch(fc=PURPLE, label='reporting in the new map'),
    Patch(fc=LAVENDER, label='old map, replaced'),
    Patch(fc=GREEN, label='reboot observed'),
    Patch(fc='#f7fafc', ec=GREY, lw=.3, label='no coverage')],
    fontsize=6.3, ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.04),
    columnspacing=1.2, handlelength=1.6)

fig.savefig(FIG / 'f9_guard_episodes.pdf')
fig.savefig(SCRATCH / 'f9.png', dpi=150)
plt.close(fig)
print('wrote f9_guard_episodes.pdf with OS and boot strips')
