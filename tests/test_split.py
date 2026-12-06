import numpy as np

from vibfault.experiment import _split_time, augment


def test_time_split_has_gap_and_no_overlap():
    y = np.repeat([0, 1], 50)
    load = np.zeros(100, int)
    tr, te = _split_time(y, load)
    assert not (tr & te).any()
    for c in (0, 1):
        idx = np.flatnonzero(y == c)
        assert idx[tr[idx]].max() + 2 <= idx[te[idx]].min()


def test_augment_keeps_clean_copy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 64)).astype(np.float32)
    xa, ya = augment(x, np.arange(5), rng, copies=2)
    assert xa.shape == (15, 64) and (xa[:5] == x).all() and (ya[5:10] == np.arange(5)).all()
