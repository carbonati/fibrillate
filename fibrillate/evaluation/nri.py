from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import norm

from fibrillate.evaluation.metrics import compute_nri


def check_cat(prob: float, thresholds: List[float]) -> int:
    """Return the risk category index for a probability score.

    Category 0 is below the lowest threshold; higher indices are above
    progressively higher thresholds.
    """
    thresholds = sorted(thresholds)
    for i, t in enumerate(thresholds):
        if prob < t:
            return i
    return len(thresholds)


def make_cat_matrix(
    ref: np.ndarray,
    new: np.ndarray,
    indices: np.ndarray,
    thresholds: List[float],
) -> np.ndarray:
    """Build a reclassification matrix for a subset of subjects.

    Parameters
    ----------
    ref, new : array-like of float
        Reference and new model predicted probabilities.
    indices : array-like of int
        Row indices into ref/new to include (e.g. event or non-event mask).
    thresholds : list of float
        Risk category cut-points.

    Returns
    -------
    np.ndarray of shape (n_cats, n_cats) where entry [i,j] is the count
    of subjects in ref category i reclassified into new category j.
    """
    n_cats = len(thresholds) + 1
    matrix = np.zeros((n_cats, n_cats), dtype=int)
    for idx in indices:
        r = check_cat(ref[idx], thresholds)
        n = check_cat(new[idx], thresholds)
        matrix[r, n] += 1
    return matrix


def calculate_nri_with_ci(
    y_true: np.ndarray,
    y_ref: np.ndarray,
    y_new: np.ndarray,
    risk_thresholds: List[float],
    confidence_level: float = 0.95,
) -> Dict[str, Tuple[float, Tuple[float, float]]]:
    """Category-based NRI with analytical normal-approximation CIs.

    Uses the variance formula:
        Var(NRI_events) = (p_up + p_down - (p_up - p_down)^2) / n_events

    Parameters
    ----------
    y_true : array-like of int (0/1)
    y_ref : array-like of float — reference model probabilities
    y_new : array-like of float — new model probabilities
    risk_thresholds : list of float
        Category cut-points (e.g. [0.5] for two categories).
    confidence_level : float
        CI coverage probability (default 0.95).

    Returns
    -------
    dict with keys 'nri_events', 'nri_nonevents', 'nri_overall'.
    Each value is (estimate, (lower_ci, upper_ci)).
    """
    y_true = np.asarray(y_true)
    y_ref = np.asarray(y_ref, dtype=float)
    y_new = np.asarray(y_new, dtype=float)

    z = stats_norm_ppf((1 + confidence_level) / 2)

    ev_idx = np.where(y_true == 1)[0]
    nev_idx = np.where(y_true == 0)[0]
    n_ev = len(ev_idx)
    n_nev = len(nev_idx)

    def _nri_component(indices, n):
        up = down = 0
        for i in indices:
            r = check_cat(float(y_ref[i]), risk_thresholds)
            c = check_cat(float(y_new[i]), risk_thresholds)
            if c > r:
                up += 1
            elif c < r:
                down += 1
        p_up = up / max(n, 1)
        p_down = down / max(n, 1)
        nri = p_up - p_down
        var = (p_up + p_down - (p_up - p_down) ** 2) / max(n, 1)
        se = np.sqrt(max(var, 0.0))
        return nri, (nri - z * se, nri + z * se)

    nri_ev, ci_ev = _nri_component(ev_idx, n_ev)
    nri_nev_raw, ci_nev_raw = _nri_component(nev_idx, n_nev)
    # for non-events, correct direction: improving = moving down
    nri_nev = -nri_nev_raw
    ci_nev = (-ci_nev_raw[1], -ci_nev_raw[0])

    nri_overall = nri_ev + nri_nev
    se_overall = np.sqrt(
        ((ci_ev[1] - ci_ev[0]) / (2 * z)) ** 2
        + ((ci_nev[1] - ci_nev[0]) / (2 * z)) ** 2
    )
    ci_overall = (nri_overall - z * se_overall, nri_overall + z * se_overall)

    return {
        "nri_events": (float(nri_ev), (float(ci_ev[0]), float(ci_ev[1]))),
        "nri_nonevents": (float(nri_nev), (float(ci_nev[0]), float(ci_nev[1]))),
        "nri_overall": (
            float(nri_overall),
            (float(ci_overall[0]), float(ci_overall[1])),
        ),
    }


def stats_norm_ppf(p: float) -> float:
    """Percent-point function of the standard normal (avoids scipy import at module level)."""
    return float(norm.ppf(p))
