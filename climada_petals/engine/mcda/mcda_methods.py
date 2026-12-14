from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from climada_petals.engine.mcda.normalizers import VectorNormalizer
from sklearn.preprocessing import MinMaxScaler


def _saw(
    matrix: np.ndarray,
    weights: np.ndarray, ideal_best=None, ideal_worst=None) -> np.ndarray:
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

def orient_flip(x_norm, ref_norm, is_cost):
    """
    Flip cost columns of a [0, 1] scaled matrix so that higher is better.

    Parameters
    ----------
    x_norm : pandas.DataFrame
        Scaled criteria matrix in raw orientation.
    ref_norm : pandas.DataFrame
        Scaled reference rows ``"worst"`` and ``"best"`` (raw orientation).
    is_cost : pandas.Series of bool
        True for criteria to minimize, indexed by criterion.

    Returns
    -------
    x_norm, ref_norm : pandas.DataFrame
        Oriented matrix and reference rows (best row has the higher values).
    """
    x, r = x_norm.copy(), ref_norm.copy()
    cols = is_cost[is_cost].index
    x[cols] = 1.0 - x[cols]
    r[cols] = 1.0 - r[cols]
    return x, r


@dataclass(frozen=True)
class MCDAApproach:
    """
    MCDA approach and the preprocessing it requires.

    Parameters
    ----------
    name : str
        Registry key.
    fn : callable
        ``fn(matrix, weights, ideal_best, ideal_worst) -> scores``.
    default_scaler : callable
        Factory returning the default scaler.
    orient : callable
        Cost treatment, see ``orient_flip`` for the signature.
    anchors_ok : bool
        Whether user-defined bounds are meaningful (min-max-type scalers).
    """
    name: str
    fn: Callable
    default_scaler: Callable = MinMaxScaler
    orient: Callable = orient_flip
    anchors_ok: bool = True


APPROACHES = {
    "saw": MCDAApproach("saw", _saw),
    "topsis": MCDAApproach(
        "topsis",
        _topsis,
        default_scaler=VectorNormalizer,
        anchors_ok=False
    ),
}
