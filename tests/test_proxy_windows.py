import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from circuit_attribution import prefix_rule  # noqa: E402
from proxy_windows import ind1_hits  # noqa: E402


def test_ind1_hits_matches_reference_rule():
    rng = np.random.default_rng(0)
    for V in (3, 8, 50):
        tok = rng.integers(0, V, (64, 40))
        assert (ind1_hits(tok, 0) == prefix_rule(tok, 1, 0)).all()
