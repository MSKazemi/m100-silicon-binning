"""Exact confidence intervals for the paper's headline proportions.

Several proportions were reported as point estimates. Small counts especially (20 relabelling
events of 105) carry uncertainty that a reader cannot reconstruct from the point value.
Clopper-Pearson for counts of sockets and events. The held-out staticity figure counts socket-DAYS,
which are anything but independent (all its errors sit on 89 sockets), so its interval resamples
whole racks instead; Clopper-Pearson over the 839,067 days gave [96.73, 96.81], about 29x too narrow.

Event RATES are not computed here any more. An earlier version divided by hard-coded exposures
(1,968 or 1,960 sockets x 2.55 years) that matched neither the steady-state window the events were
counted in nor the observed exposure, and printed 5.98 per 10,000 socket-years and 1.92 % per
socket-year. The rates now come from the exposure they were measured over:
  exposure_rates.py              matched-exposure point rates and exact Poisson intervals
  lifecycle_taxonomy_errors.py   node- and rack-cluster bootstrap intervals, and the share of die
                                 changes that are dies moved between sockets rather than new silicon
"""
from pathlib import Path

import numpy as np
import pandas as pd

from lifecycle_common import clean_sets, cp_ci as cp, load_daily

print('=== proportions (Clopper-Pearson, exact) ===')
for lab, k, n in [
    ('sockets that never change configuration', 1756, 1962),
    ('steady-state node-level events that are RELABEL', 20, 105),
    ('steady-state node-level events that are CPU-SWAP (incl. ?)', 74, 105),
    ('sockets with a fleet-unique harvest map', 97, 1962),
]:
    lo, hi = cp(k, n)
    print(f'  {lab:<58} {100*k/n:6.2f}%  95% CI [{100*lo:.2f}, {100*hi:.2f}]  (k={k}/{n})')

print('\n=== held-out staticity: map from 2020-03..2021-06 predicts 2021-07..2022-09 ===')
sets = clean_sets(load_daily(Path(__file__).resolve().parent.parent))
cut = pd.Timestamp('2021-07-01', tz='UTC')
key = ['node', 'socket']
first = (sets[sets.day < cut].groupby(key)['mask'].agg(lambda s: s.value_counts().idxmax())
         .rename('pred').reset_index())
held = sets[sets.day >= cut].merge(first, on=key)
held['ok'] = held['mask'] == held['pred']
bad = int((~held.groupby(key)['ok'].all()).sum())
print(f"  {held.ok.sum()}/{len(held)} = {100*held.ok.mean():.2f}% correct; "
      f"errors on {bad} of {held.groupby(key).ngroups} sockets")
racks = held.groupby(held.node // 20)['ok'].agg(['sum', 'size']).to_numpy(float)
draw = np.random.default_rng(0).integers(0, len(racks), (10_000, len(racks)))
boot = racks[draw, 0].sum(1) / racks[draw, 1].sum(1)
lo, hi = np.percentile(100 * boot, [2.5, 97.5])
print(f'  95% CI [{lo:.1f}, {hi:.1f}]  (10,000 resamples of {len(racks)} racks)')

print('\nevent rates: see exposure_rates.py and lifecycle_taxonomy_errors.py')
