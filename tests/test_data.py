import numpy as np
from src.data import make_pairs, make_split

P = 113


def test_pairs_and_labels():
    tok, lab = make_pairs(P)
    assert tok.shape == (P * P, 3) and lab.shape == (P * P,)
    assert len({tuple(r) for r in tok[:, :2].tolist()}) == P * P  # every ordered pair once
    assert (tok[:, 2] == P).all()
    assert ((tok[:, 0] + tok[:, 1]) % P == lab).all()
    assert lab.max() == P - 1


def test_split_sizes_and_disjoint():
    s = make_split(P, 0.3, 0.1, 0)
    n = P * P
    assert len(s.train) == round(n * 0.3) and len(s.val) == round(n * 0.1)
    assert len(s.train) + len(s.val) + len(s.test) == n
    sets = [set(s.train), set(s.val), set(s.test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(sets[0] | sets[1] | sets[2]) == n


def test_split_deterministic():
    a, b, c = make_split(P, 0.3, 0.1, 0), make_split(P, 0.3, 0.1, 0), make_split(P, 0.3, 0.1, 1)
    assert np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)
    assert not np.array_equal(a.train, c.train)
