"""Held-out predictive evaluation for per-example importance scores (numpy only).

Question answered: does a circuit-importance feature improve out-of-fold prediction of a student's per-example
outcome beyond label class, teacher confidence/entropy and (optionally) the student's own early difficulty?
Features are rank-normalized; the label class enters as an in-fold target encoding (class mean of the outcome,
shrunk to the global mean), so class-level effects are credited to the baseline, not to importance.
"""
import numpy as np
from scipy import stats


def rank_norm(x):
    x = np.asarray(x, dtype=float)
    r = stats.rankdata(x) / len(x)
    return r - 0.5


def class_means(values, cls, n_classes):
    mu = np.zeros(n_classes)
    for c in range(n_classes):
        sel = cls == c
        mu[c] = values[sel].mean() if sel.any() else 0.0
    return mu


def residualize_by_class(score_grid, cls_grid, n_classes):
    """Per-grid-row score minus its class mean over the whole grid (no outcomes used)."""
    return score_grid - class_means(score_grid, cls_grid, n_classes)[cls_grid]


def target_encode(cls_tr, y_tr, cls_te, n_classes, shrink=5.0):
    g = y_tr.mean()
    out = np.zeros(n_classes)
    for c in range(n_classes):
        sel = cls_tr == c
        out[c] = (y_tr[sel].sum() + shrink * g) / (sel.sum() + shrink)
    return out[cls_tr], out[cls_te]


def _design(F):
    return np.column_stack([np.ones(len(F)), F, F ** 2]) if F.shape[1] else np.ones((len(F), 1))


def ridge(Xtr, ytr, Xte, lam=1.0):
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    A[0, 0] -= lam                                         # no penalty on the intercept
    return Xte @ np.linalg.solve(A, Xtr.T @ ytr)


def cv_spearman(feats, y, cls, n_classes, n_folds=5, seed=0, lam=1.0):
    """Out-of-fold Spearman between predictions and y. feats: [n, k] rank-normalized columns (may be empty).
    Class target-encoding is recomputed inside each fold."""
    n = len(y)
    rng = np.random.default_rng(seed)
    fold = rng.permutation(n) % n_folds
    oof = np.zeros(n)
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        etr, ete = target_encode(cls[tr], y[tr], cls[te], n_classes)
        Xtr = _design(np.column_stack([feats[tr], etr[:, None]])) if feats.shape[1] else _design(etr[:, None])
        Xte = _design(np.column_stack([feats[te], ete[:, None]])) if feats.shape[1] else _design(ete[:, None])
        oof[te] = ridge(Xtr, y[tr], Xte, lam)
    return float(stats.spearmanr(oof, y)[0])
