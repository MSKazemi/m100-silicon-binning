"""Two follow-up checks on the structure results (submission preparation, 2026-12-25).

1. WHOLE SLICES ON EVERY 16-CORE DAY. The paper's pair test used clean socket-days only (16 cores,
   each above 90 % of the expected samples). The same test needs only sensor presence, so it is
   repeated here on every socket-day that reports exactly 16 cores, however few samples it has.
   Also lists the sockets that never have a clean day and are therefore left without a map.

2. RACKS THAT DEPART FROM THEIR LOT. rack_lot.py tests between-rack variance within the lots, which
   averages over racks and can miss a single unusual one. Here the statistic is the largest
   |rack rate - lot rate| for slice 0 over the racks of a lot, against 20,000 permutations of whole
   nodes among the racks of that lot, so the search over racks is part of the null. The profile of
   the most extreme rack is printed over all twelve slices.

Reads daily/ and the committed maps only; about 15 s. p = (b+1)/(B+1).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
EXPECT, B = 4320, 20000
EVEN = 0x555555                                   # bits of cores 0, 2, 4, ... 22


def day_table(path):
    """One row per socket-day of a month: cores present, cores above 90 %, whole slices or not."""
    d = pd.read_parquet(path, columns=['node', 'socket', 'core', 'day', 'n'])
    d = d[d.n > 0]
    d = d.assign(bit=np.left_shift(np.int64(1), d.core.astype('int64')), full=d.n > .9 * EXPECT)
    g = d.groupby(['node', 'socket', 'day']).agg(cores=('bit', 'size'), full=('full', 'sum'),
                                                 bits=('bit', 'sum')).reset_index()
    b = g.bits.to_numpy('int64')
    return g.assign(whole=(b & EVEN) == ((b >> 1) & EVEN)).drop(columns='bits')


def all_days():
    with ThreadPoolExecutor(4) as ex:
        return pd.concat(ex.map(day_table, sorted((root.parent / 'daily').glob('daily_*.parquet'))))


def rack_extreme(M, K, racks, k=0, draws=B, seed=47):
    """Largest |rack rate - lot rate| of slice k over `racks`, with a node-permutation p-value."""
    node, rack = K[:, 0], K[:, 0] // 20
    sel = np.isin(rack, racks)
    nodes, inv = np.unique(node[sel], return_inverse=True)
    y = np.bincount(inv, weights=M[sel, k])       # harvested sockets per node
    n = np.bincount(inv).astype(float)            # sockets with a map per node
    r = np.searchsorted(racks, nodes // 20)
    lot = y.sum() / n.sum()

    def rates(o):
        return np.bincount(r, weights=y[o]) / np.bincount(r, weights=n[o])

    obs = rates(np.arange(len(nodes)))
    j = int(np.argmax(np.abs(obs - lot)))
    rng = np.random.default_rng(seed)
    null = np.array([np.abs(rates(rng.permutation(len(nodes))) - lot).max() for _ in range(draws)])
    p = (1 + (null >= abs(obs[j] - lot) - 1e-12).sum()) / (draws + 1)
    return dict(rack=int(racks[j]), rate=float(obs[j]), lot=float(lot), p=float(p), rates=obs)


def main():
    g = all_days()
    s16 = g[g.cores == 16]
    clean = s16[s16.full == 16]
    print('=== 1. whole slices ===')
    print(f'  clean socket-days            : {len(clean):,}, not whole slices: {(~clean.whole).sum()}')
    print(f'  all socket-days with 16 cores: {len(s16):,}, not whole slices: {(~s16.whole).sum()}')
    have = pd.MultiIndex.from_frame(clean[['node', 'socket']].drop_duplicates())
    alls = pd.MultiIndex.from_frame(g[['node', 'socket']].drop_duplicates())
    miss = alls.difference(have)
    days = g.set_index(['node', 'socket']).loc[miss].groupby(level=[0, 1]).size()
    print(f'  sockets without a clean day  : {len(miss)} '
          + ', '.join(f'{n}p{s} ({days[(n, s)]} d)' for n, s in miss))

    M = np.load(root / 'harvest_maps_full.npy').astype(int)
    K = np.load(root / 'harvest_keys_full.npy')
    print('\n=== 2. the rack that departs most from its lot, slice 0 ===')
    for name, racks in (('A', np.arange(22)), ('B', np.arange(22, 49))):
        e = rack_extreme(M, K, racks)
        rk = K[:, 0] // 20
        me, rest = rk == e['rack'], np.isin(rk, racks) & (rk != e['rack'])
        print(f"  Lot {name}: rack {e['rack']}, {M[me, 0].sum()} of {me.sum()} sockets "
              f"({100 * e['rate']:.1f} %) against {100 * M[rest, 0].mean():.1f} % in the other racks; "
              f"max-statistic p = {e['p']:.4f} ({B:,} node permutations)")
        print('    rack   ' + ' '.join(f'{100 * v:4.0f}' for v in M[me].mean(0)))
        print('    others ' + ' '.join(f'{100 * v:4.0f}' for v in M[rest].mean(0)))


if __name__ == '__main__':
    main()
