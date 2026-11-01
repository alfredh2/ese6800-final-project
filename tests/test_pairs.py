import math
import numpy as np
import pytest
import torch
from src.analysis.circuits import (FourierGrid, circuit_status, milestones, neuron_frequency_stats, select_key_frequencies)
from src.analysis.pairs import lag, overlap_pvalue, relative_steps

P = 113


@pytest.fixture(scope="module")
def grid():
    return FourierGrid(P)


def _acts(freqs, grid):
    a = torch.arange(P).repeat_interleave(P).double(); b = torch.arange(P).repeat(P).double()
    return torch.stack([torch.relu(torch.cos(2 * math.pi * w * (a + b) / P + 0.3 * i)) for i, w in enumerate(freqs)], 1)


def test_key_frequencies_are_selected_per_model_independently(grid):
    # two "students" whose neurons use different frequencies get different key sets; neither depends on a teacher
    teacher_like = select_key_frequencies(neuron_frequency_stats(_acts([5, 5, 8, 44, 50], grid), grid)[0])
    s1 = select_key_frequencies(neuron_frequency_stats(_acts([21, 21, 26, 30], grid), grid)[0])
    s2 = select_key_frequencies(neuron_frequency_stats(_acts([5, 13, 13, 44], grid), grid)[0])
    assert teacher_like == [5, 8, 44, 50] and s1 == [21, 26, 30] and s2 == [5, 13, 44]
    assert set(s1) & set(teacher_like) == set()  # no forced agreement


def _report(base, key_acc, rand_acc):
    return {"baseline": {"val_acc": base}, "embed": {"key_all": {"val_acc": key_acc}, "random_nonkey": {"val_acc": {"mean": rand_acc}}}}


def test_status_established_requires_generalization_compactness_and_specificity():
    ok = circuit_status(1.0, 4, 0.7, _report(1.0, 0.02, 1.0))
    assert ok == ("established", [])
    assert circuit_status(1.0, 4, 0.7, _report(1.0, 0.9, 1.0))[0] == "candidate"        # key removal harmless
    assert circuit_status(1.0, 4, 0.7, _report(1.0, 0.02, 0.5))[0] == "candidate"       # controls hurt as well
    assert circuit_status(1.0, 30, 0.7, _report(1.0, 0.02, 1.0))[0] == "candidate"      # diffuse set
    assert circuit_status(1.0, 4, 0.05, _report(1.0, 0.02, 1.0))[0] == "candidate"      # no specialised neurons


def test_non_converged_model_is_always_candidate_with_reason():
    status, reasons = circuit_status(0.5, 3, 0.9, _report(0.5, 0.0, 0.5))
    assert status == "candidate" and any("did not generalize" in r for r in reasons)
    status, _ = circuit_status(0.016, 27, 0.0, _report(0.016, 0.001, 0.012))
    assert status == "candidate"


def _rows(n=40, kind="good"):
    rows = []
    for i in range(n):
        t = i / (n - 1)
        rows.append(dict(step=i * 100, key_logit_energy_frac=t, full_train_acc=1.0 if i > 5 else 0.3,
                         excluded_train_acc=(1 - t) if i > 5 else 0.3, restricted_val_acc=min(1.0, 2 * t),
                         restricted_rand_val_acc=0.05, full_val_acc=1.0 if t > 0.8 else 0.02,
                         embabl_key_train_acc=1 - t, embabl_rand_train_acc=1.0))
    return rows


def test_milestones_ordered_and_none_when_never_reached():
    ms = milestones(_rows(), n_key=4)
    assert ms["detect"] is not None and ms["generalize"] is not None
    assert ms["dependence"] is not None and ms["dependence_emb"] is not None
    flat = _rows()
    for r in flat:
        r["full_val_acc"] = 0.1; r["restricted_val_acc"] = 0.1
    ms = milestones(flat, n_key=4)
    assert ms["generalize"] is None and ms["sufficient"] is None  # never fabricated


def test_milestones_do_not_credit_lenient_or_unspecific_sets():
    rows = _rows()
    for r in rows:
        r["restricted_rand_val_acc"] = 0.9   # control also recovers the answer -> restricted accuracy is not specific
    assert milestones(rows, n_key=4)["sufficient"] is None
    rows = _rows()
    for r in rows:
        r["key_logit_energy_frac"] = 0.3     # large candidate set: 0.3 is below 3x chance for n=27 (0.48)
    assert milestones(rows, n_key=27)["detect"] is None and milestones(rows, n_key=4)["detect"] is not None
    # dependence is not credited while the model has not fit the training set
    rows = _rows()
    for r in rows:
        r["full_train_acc"] = 0.3; r["excluded_train_acc"] = 0.0; r["embabl_key_train_acc"] = 0.0
    ms = milestones(rows, n_key=4)
    assert ms["dependence"] is None and ms["dependence_emb"] is None


def test_pair_helpers():
    assert relative_steps([100, 200], 150) == [-50, 50] and relative_steps([1], None) is None
    assert lag({"a": 10, "b": 4}, "a", "b") == 6 and lag({"a": 10}, "a", "b") is None
    assert overlap_pvalue(4, 4, 4) < 1e-4 and overlap_pvalue(4, 27, 0) == pytest.approx(1.0)
    assert 0 < overlap_pvalue(4, 6, 3) < 0.01
