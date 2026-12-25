"""Slice-granularity test on Summit's public telemetry (OI-10). READY TO RUN, NOT YET RUN.

Summit is the same IBM AC922 platform with 22-core POWER9 parts, so two of the 24 core positions are
disabled on each die instead of eight. Its public power and thermal dataset
(doi:10.13139/OLCF/1861393, CC BY 4.0) documents one temperature column per core position and socket,
`p{0,1}_core{0..23}_temp`, except that core 13 is missing from the schema on both sockets. Nothing
from that dataset has been read by this project yet: the download goes through Globus and needs a
login. One day of `powtemp_1min_mean/` is enough.

    python analysis/summit_replication.py DIR_WITH_PARQUET_FILES

If the two disabled cores are chosen independently they form a slice (2k, 2k+1) with probability
12/276 = 4.3 %; whole-slice harvesting predicts 100 %. Core 13 is unobserved, so each socket is
classified on the 23 visible positions:

    two silent, forming a slice             -> whole slice
    two silent, not forming a slice         -> NOT a slice
    only core 12 silent                     -> slice 6, partner unobserved (counted separately)
    only one silent, and not core 12        -> core 13 is off without core 12, so NOT a slice
    anything else                           -> not a 22-core reading, excluded and counted

The rate is quoted on the first two rows and the fourth, all of which can fail; the third row cannot
distinguish a slice from cores 12 and 13 failing separately, and is reported but not counted.
"""
import sys
from pathlib import Path

import numpy as np

MISSING = 13                                       # not in the published schema, either socket
VISIBLE = [c for c in range(24) if c != MISSING]
CHANCE = 12 / 276
LABELS = ('slice', 'not_slice', 'slice6_partner_unseen', 'other')


def classify(present):
    """present: (sockets, 24) bool; column 13 is ignored. Returns one index into LABELS per row."""
    off = ~np.asarray(present, bool)
    off[:, MISSING] = False
    n = off.sum(1)
    pairs = (off[:, 0::2] & off[:, 1::2]).any(1)
    out = np.full(len(off), 3)
    out[n == 2] = np.where(pairs[n == 2], 0, 1)
    out[n == 1] = np.where(off[n == 1, 12], 2, 1)
    return out


def presence(files, min_share=0.5):
    """{(hostname, socket): 24-bool row}. A core is present if it reports in at least `min_share`
    of the socket's rows that carry any core reading."""
    import pyarrow.parquet as pq
    seen = {}
    for f in files:
        pf = pq.ParquetFile(f)
        names = set(pf.schema_arrow.names)
        for s in (0, 1):
            cols = {c: f'p{s}_core{c}_temp' for c in VISIBLE if f'p{s}_core{c}_temp' in names}
            if len(cols) != len(VISIBLE):
                raise SystemExit(f'{f}: {len(cols)} of {len(VISIBLE)} per-core columns for socket {s}')
            for b in pf.iter_batches(columns=['hostname', *cols.values()]):
                d = b.to_pandas()
                v = np.zeros((len(d), 24), bool)
                for c, name in cols.items():
                    x = d[name].to_numpy(float, na_value=np.nan)
                    v[:, c] = np.isfinite(x) & (x > 0)
                live = v.any(1)
                hosts, inv = np.unique(d.hostname.to_numpy(str)[live], return_inverse=True)
                cnt = np.zeros((len(hosts), 25), 'int64')
                np.add.at(cnt[:, :24], inv, v[live])
                cnt[:, 24] = np.bincount(inv, minlength=len(hosts))
                for h, row in zip(hosts, cnt):
                    seen[h, s] = seen.get((h, s), 0) + row
    return {k: r[:24] >= min_share * r[24] for k, r in seen.items()}


def main(folder):
    files = sorted(Path(folder).rglob('*.parquet'))
    if not files:
        raise SystemExit(f'no parquet files under {folder}')
    P = presence(files)
    A = np.array(list(P.values()))
    k = np.bincount(classify(A), minlength=4)
    print(f'{len(files)} files, {len(A)} sockets, {len({h for h, _ in P})} hosts')
    for name, n in zip(LABELS, k):
        print(f'  {name:<24}{n:6d}')
    if k[0] + k[1]:
        print(f'whole-slice share {k[0] / (k[0] + k[1]):.4%} of {k[0] + k[1]} testable sockets '
              f'(independent cores: {CHANCE:.1%})')
    off = ~A
    off[:, MISSING] = False
    print('sockets with each position silent:', off.sum(0).tolist())


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
