"""Aggregation and statistics for the 30 paired student analyses (Phase 2 final stage).

Conventions: a milestone that was never reached is None (never fabricated). Step-valued comparisons are given
two ways: over pairs where both values are defined, and with undefined values imputed at the training cap
(a lower bound for a right-censored step). Uncertainty is a two-stage bootstrap (resample configurations, then
pairs within them) next to the plain pair-level bootstrap; with 3 configurations the former is coarse.
"""
import numpy as np
from scipy import stats

CAP = 30000
POP = 56


def impute(values, cap=CAP):
    return [cap if v is None else v for v in values]


def paired_diffs(sup, kd, cap=None):
    """Differences supervised - KD (positive = KD earlier) for one milestone over aligned pairs.
    cap=None: only pairs where both are defined. cap=int: undefined values replaced by cap (lower bound)."""
    sup, kd = list(sup), list(kd)
    out = dict(n_pairs=len(sup), n_sup_undefined=sum(v is None for v in sup), n_kd_undefined=sum(v is None for v in kd))
    if cap is not None:
        sup, kd = impute(sup, cap), impute(kd, cap)
    keep = [i for i in range(len(sup)) if sup[i] is not None and kd[i] is not None]
    out["idx"] = keep
    out["diffs"] = np.array([sup[i] - kd[i] for i in keep], float)
    out["n_used"] = len(keep)
    return out


def dz(diffs):
    d = np.asarray(diffs, float)
    return float("nan") if len(d) < 2 or d.std(ddof=1) == 0 else float(d.mean() / d.std(ddof=1))


def pair_bootstrap_mean(diffs, B=20000, seed=0):
    d = np.asarray(diffs, float)
    if len(d) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def hierarchical_bootstrap_mean(groups, B=20000, seed=0):
    """groups: {config: array of paired values}. Resample configs with replacement, then values within each
    drawn config; statistic = mean of the pooled draw. Empty groups are ignored."""
    g = {k: np.asarray(v, float) for k, v in groups.items() if len(v) > 0}
    if not g:
        return (float("nan"), float("nan"))
    names, rng = list(g), np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        vals = []
        for name in rng.choice(names, len(names)):
            v = g[name]
            vals.append(v[rng.integers(0, len(v), len(v))])
        out[b] = np.concatenate(vals).mean()
    return tuple(np.percentile(out, [2.5, 97.5]))


def summarize_groups(groups, B=20000, seed=0):
    """Per-group and pooled descriptives of paired differences with both bootstrap intervals."""
    res = {}
    for k, v in groups.items():
        v = np.asarray(v, float)
        res[k] = dict(n=len(v), mean=float(v.mean()) if len(v) else float("nan"), median=float(np.median(v)) if len(v) else float("nan"),
                      sd=float(v.std(ddof=1)) if len(v) > 1 else float("nan"), dz=dz(v), ci_pair=pair_bootstrap_mean(v, B, seed))
    pooled = np.concatenate([np.asarray(v, float) for v in groups.values()]) if groups else np.array([])
    res["POOLED"] = dict(n=len(pooled), mean=float(pooled.mean()) if len(pooled) else float("nan"),
                         median=float(np.median(pooled)) if len(pooled) else float("nan"),
                         sd=float(pooled.std(ddof=1)) if len(pooled) > 1 else float("nan"), dz=dz(pooled),
                         ci_pair=pair_bootstrap_mean(pooled, B, seed), ci_hier=hierarchical_bootstrap_mean(groups, B, seed),
                         n_configs=sum(len(v) > 0 for v in groups.values()))
    return res


def overlap_stats(student_set, teacher_set, population=POP):
    """Overlap with a teacher set and its random-set expectation given the set sizes.
    recall = |S&T|/|T| (expected n/population); precision = |S&T|/|S| (expected |T|/population)."""
    S, T = set(student_set), set(teacher_set)
    ov = len(S & T)
    recall = ov / len(T) if T else float("nan")
    precision = ov / len(S) if S else float("nan")
    return dict(overlap=ov, n=len(S), k=len(T), recall=recall, precision=precision,
                exp_recall=len(S) / population, exp_precision=len(T) / population,
                excess_recall=recall - len(S) / population, excess_precision=precision - len(T) / population)


def spearman(x, y):
    """(rho, n) over aligned pairs where both are defined; nan if fewer than 3 points or a constant input."""
    pts = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pts) < 3:
        return float("nan"), len(pts)
    a, b = zip(*pts)
    if len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan"), len(pts)
    return float(stats.spearmanr(a, b)[0]), len(pts)


def crosstab(reached, generalized):
    """2x2 counts: rows milestone reached (yes/no), columns generalized (yes/no)."""
    c = dict(reached_gen=0, reached_nogen=0, notreached_gen=0, notreached_nogen=0)
    for r, g in zip(reached, generalized):
        c[("reached" if r else "notreached") + "_" + ("gen" if g else "nogen")] += 1
    return c
