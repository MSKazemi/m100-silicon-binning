"""summit_replication.py on synthetic sockets: the test must be able to fail, and to see past the
core-13 column that Summit's published schema lacks. No Summit data is used."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
import summit_replication as sr  # noqa: E402


def die(*off):
    p = np.ones(24, bool)
    p[list(off)] = False
    return p


def test_each_case():
    rows = [die(4, 5), die(5, 6), die(12, 13), die(3, 13), die(), die(0, 1, 2, 3)]
    got = [sr.LABELS[i] for i in sr.classify(np.array(rows))]
    assert got == ['slice', 'not_slice', 'slice6_partner_unseen', 'not_slice', 'other', 'other']


def test_independent_cores_give_the_chance_rate():
    pairs = [(a, b) for a in range(24) for b in range(a + 1, 24)]
    k = np.bincount(sr.classify(np.array([die(*p) for p in pairs])), minlength=4)
    # eleven slices are testable; slice 6 is the one pair whose partner is unseen
    assert k.tolist() == [11, 264, 1, 0] and len(pairs) == 276


def test_reads_parquet_and_ignores_sporadic_gaps(tmp_path):
    rng = np.random.default_rng(0)
    truth = {('a01n01', 0): die(8, 9), ('a01n01', 1): die(12, 13),
             ('h24n18', 0): die(1, 2), ('h24n18', 1): die(22, 23)}
    frames = []
    for h in ('a01n01', 'h24n18'):
        d = {'hostname': [h] * 200}
        for s in (0, 1):
            for c in sr.VISIBLE:
                x = np.full(200, 45., 'float32') if truth[h, s][c] else np.full(200, np.nan, 'float32')
                x[rng.random(200) < .05] = np.nan            # lost samples
                d[f'p{s}_core{c}_temp'] = x
        frames.append(pd.DataFrame(d))
    pd.concat(frames).to_parquet(tmp_path / 'day.parquet')
    P = sr.presence([tmp_path / 'day.parquet'])
    got = {k: sr.LABELS[i] for k, i in zip(P, sr.classify(np.array(list(P.values()))))}
    assert got == {('a01n01', 0): 'slice', ('a01n01', 1): 'slice6_partner_unseen',
                   ('h24n18', 0): 'not_slice', ('h24n18', 1): 'slice'}
