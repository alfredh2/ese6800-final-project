"""Helpers for comparing paired supervised/KD student analyses (Step 4)."""
from scipy import stats


def overlap_pvalue(k_teacher, n_student, overlap, population=56):
    """P(overlap >= observed) if the student's key set were a uniformly random subset of the 56 frequencies
    (hypergeometric tail). Informational only: frequency agreement is not required for a valid circuit."""
    return float(stats.hypergeom.sf(overlap - 1, population, k_teacher, n_student))


def lag(ms, later, earlier):
    """Steps between two milestones of one model (None if either was not reached)."""
    a, b = ms.get(later), ms.get(earlier)
    return None if a is None or b is None else a - b


def relative_steps(steps, generalize_step):
    """Steps relative to a run's sustained-95% generalization step; None for runs that never generalized."""
    return None if generalize_step is None else [s - generalize_step for s in steps]
