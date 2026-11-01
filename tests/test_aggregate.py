import numpy as np
import pytest
from src.analysis.aggregate import (CAP, crosstab, dz, hierarchical_bootstrap_mean, impute, overlap_stats, pair_bootstrap_mean,
                                    paired_diffs, spearman, summarize_groups)


def test_impute_only_replaces_none():
    assert impute([5, None, 7]) == [5, CAP, 7]


def test_paired_diffs_missing_and_censoring():
    sup = [20000, None, None, 8000]
    kd = [12000, 9000, None, 17000]
    d = paired_diffs(sup, kd)
    assert d["n_pairs"] == 4 and d["n_sup_undefined"] == 2 and d["n_kd_undefined"] == 1
    assert d["n_used"] == 2 and d["diffs"].tolist() == [8000, -9000]          # only pairs where both defined
    c = paired_diffs(sup, kd, cap=CAP)                                          # lower-bound imputation
    assert c["n_used"] == 4 and c["diffs"].tolist() == [8000, 21000, 0, -9000]
    assert (c["diffs"][1] > 0)  # a censored supervised run counts as at least the cap: KD advantage is a lower bound


def test_all_undefined_gives_empty_not_fabricated():
    d = paired_diffs([None, None], [None, None])
    assert d["n_used"] == 0 and len(d["diffs"]) == 0
    assert np.isnan(pair_bootstrap_mean(d["diffs"])[0]) and np.isnan(hierarchical_bootstrap_mean({"A": d["diffs"]})[0])


def test_bootstrap_cis_deterministic_and_bracket_constant_effect():
    d = np.full(10, 3.0)
    assert pair_bootstrap_mean(d, B=500, seed=1) == (3.0, 3.0)
    assert hierarchical_bootstrap_mean({"A": d, "B": d, "C": d}, B=500, seed=1) == (3.0, 3.0)
    x = np.random.default_rng(0).normal(5, 1, 30)
    assert pair_bootstrap_mean(x, 2000, 3) == pair_bootstrap_mean(x, 2000, 3)


def test_hierarchical_interval_is_wider_when_configs_differ():
    rng = np.random.default_rng(0)
    groups = {"A": rng.normal(0, 1, 10), "B": rng.normal(6, 1, 10), "C": rng.normal(12, 1, 10)}
    pooled = np.concatenate(list(groups.values()))
    lo_p, hi_p = pair_bootstrap_mean(pooled, 4000, 0)
    lo_h, hi_h = hierarchical_bootstrap_mean(groups, 4000, 0)
    assert (hi_h - lo_h) > 2 * (hi_p - lo_p)


def test_summarize_groups_counts_and_effect_size():
    g = {"A": np.array([1.0, 3.0]), "B": np.array([2.0, 2.0, 5.0]), "C": np.array([])}
    s = summarize_groups(g, B=300)
    assert s["A"]["n"] == 2 and s["C"]["n"] == 0 and s["POOLED"]["n"] == 5 and s["POOLED"]["n_configs"] == 2
    assert s["POOLED"]["mean"] == pytest.approx(13 / 5)
    assert dz([1.0, 1.0]) != dz([1.0, 1.0]) or np.isnan(dz([1.0, 1.0]))  # zero variance -> nan


def test_overlap_stats_random_expectation_uses_set_sizes():
    o = overlap_stats([5, 8, 44], [5, 8, 44, 50])
    assert o["overlap"] == 3 and o["recall"] == 0.75 and o["precision"] == 1.0
    assert o["exp_recall"] == pytest.approx(3 / 56) and o["excess_recall"] == pytest.approx(0.75 - 3 / 56)
    big = overlap_stats(list(range(1, 28)), [5, 8, 44, 50])  # a 27-frequency diffuse set
    assert big["exp_recall"] == pytest.approx(27 / 56) and big["recall"] == 0.5 and big["excess_recall"] < 0.03


def test_spearman_handles_missing_and_constants():
    rho, n = spearman([1, 2, 3, None, 5], [2, 4, 6, 7, None])
    assert n == 3 and rho == pytest.approx(1.0)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3])[0]) and np.isnan(spearman([1, 2], [1, 2])[0])


def test_crosstab():
    c = crosstab([True, True, False, False], [True, False, True, False])
    assert c == dict(reached_gen=1, reached_nogen=1, notreached_gen=1, notreached_nogen=1)
