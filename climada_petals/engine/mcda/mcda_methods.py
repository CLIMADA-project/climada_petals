from enum import Enum

import numpy as np


class MCDAApproach(Enum):
    SAW = "saw"
    TOPSIS = "topsis"


def _saw(
    matrix: np.ndarray,
    weights: np.ndarray,
    ideal_best=None, ideal_worst=None) -> np.ndarray:
    """Simple Additive Weighting.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_options, n_criteria)
        Normalized criteria values.
    weights : np.ndarray, shape (n_criteria,)
        Normalized weights summing to 1.
    criteria_types : np.ndarray, shape (n_criteria,)
        +1 for maximization, -1 for minimization criteria.

    Returns
    -------
    np.ndarray, shape (n_options,)
        SAW scores.
    """
    return matrix @ weights


def _topsis(matrix, weights, ideal_best=None, ideal_worst=None):
    """
    TOPSIS closeness, with optional fixed ideal points.

    Parameters
    ----------
    matrix : numpy.ndarray, shape (n_options, n_criteria)
        Normalized criteria values (higher is better).
    weights : numpy.ndarray, shape (n_criteria,)
        Normalized weights summing to 1.
    ideal_best, ideal_worst : numpy.ndarray, shape (n_criteria,), optional
        Ideal and anti-ideal points in normalized space. Default to the
        observed column max and min.

    Returns
    -------
    numpy.ndarray, shape (n_options,)
        Closeness scores in [0, 1].
    """
    weighted = matrix * weights
    best = weighted.max(axis=0) if ideal_best is None else ideal_best * weights
    worst = weighted.min(axis=0) if ideal_worst is None else ideal_worst * weights
    d_best = np.linalg.norm(weighted - best, axis=1)
    d_worst = np.linalg.norm(weighted - worst, axis=1)
    return d_worst / (d_best + d_worst)


APPROACH_FN = {
    MCDAApproach.SAW: _saw,
    MCDAApproach.TOPSIS: _topsis,
}
