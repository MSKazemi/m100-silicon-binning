"""rack_outliers.py: whole slices on every 16-core day, and the rack that departs from its lot."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
import rack_outliers as ro  # noqa: E402


@pytest.fixture(scope='module')
def days():
    return ro.all_days()


def test_every_16_core_day_disables_whole_slices(days):
    s16 = days[days.cores == 16]
    assert len(s16) == 1_671_041 and s16.whole.all()
    assert (s16.full == 16).sum() == 1_517_473


def test_the_pair_check_can_fail(days):
    # a socket that lost one core of a slice (15 present) must not count as whole slices
    assert not days[days.cores == 15].whole.any()


def test_sockets_without_a_map_have_no_clean_day(days):
    clean = days[(days.cores == 16) & (days.full == 16)]
    miss = set(zip(days.node, days.socket)) - set(zip(clean.node, clean.socket))
    assert miss == {(n, s) for n in (981, 982, 983) for s in (0, 1)}


def test_rack_47_departs_from_lot_b_and_no_rack_from_lot_a():
    M = np.load(ROOT / 'analysis' / 'harvest_maps_full.npy').astype(int)
    K = np.load(ROOT / 'analysis' / 'harvest_keys_full.npy')
    b = ro.rack_extreme(M, K, np.arange(22, 49), draws=4000)
    assert b['rack'] == 47 and b['rate'] == pytest.approx(28 / 40) and b['p'] < 0.01
    assert ro.rack_extreme(M, K, np.arange(22), draws=1000)['p'] > 0.2


def test_max_statistic_is_calibrated_on_a_homogeneous_lot():
    rng = np.random.default_rng(0)
    K = np.array([(n, s) for n in range(200) for s in (0, 1)])
    p = [ro.rack_extreme(rng.random((400, 1)) < .4, K, np.arange(10), draws=200, seed=i)['p']
         for i in range(60)]
    assert 0.3 < np.mean(p) < 0.7
