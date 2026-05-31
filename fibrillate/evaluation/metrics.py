from functools import partial
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats
from sklearn import metrics as sk_metrics


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Area under the ROC curve. Returns None if only one class is present."""
    if len(np.unique(y_true)) < 2:
        return None
    return sk_metrics.roc_auc_score(y_true, y_score)


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Optimal decision threshold via the Youden index (J = sensitivity + specificity - 1)."""
    fpr, tpr, thresholds = sk_metrics.roc_curve(y_true, y_score)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


def compute_scores(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: Optional[float] = None,
    metrics: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute a standard set of classification metrics.

    Parameters
    ----------
    y_true : array-like of int (0/1)
    y_score : array-like of float (probabilities in [0, 1])
    threshold : float, optional
        Decision threshold. If None, uses the Youden index.
    metrics : list of str, optional
        Subset of metrics to return. Choices: auroc, sensitivity,
        specificity, ppv, npv, f1.

    Returns
    -------
    dict mapping metric name -> float
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    all_metrics = metrics or ["auroc", "sensitivity", "specificity", "ppv", "npv", "f1"]

    th = threshold if threshold is not None else youden_threshold(y_true, y_score)
    y_pred = (y_score >= th).astype(int)

    tn, fp, fn, tp = sk_metrics.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    out: Dict[str, float] = {}
    if "auroc" in all_metrics:
        out["auroc"] = compute_auroc(y_true, y_score) or float("nan")
    if "sensitivity" in all_metrics:
        out["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    if "specificity" in all_metrics:
        out["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    if "ppv" in all_metrics:
        out["ppv"] = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    if "npv" in all_metrics:
        out["npv"] = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    if "f1" in all_metrics:
        out["f1"] = sk_metrics.f1_score(y_true, y_pred, zero_division=0)
    return out


def _bootstrap_replicate(seed, score_fn, y_true, y_score):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(y_true), len(y_true))
    if len(np.unique(y_true[idx])) < 2:
        return None
    return score_fn(y_true[idx], y_score[idx])


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    alpha: float = 0.95,
    seed: int = 42,
    return_scores: bool = False,
    num_workers: Optional[int] = None,
) -> Union[Tuple[float, float], Tuple[Tuple[float, float], np.ndarray]]:
    """Non-parametric bootstrap confidence interval for a scalar metric.

    Parameters
    ----------
    y_true : array-like
    y_score : array-like
    metric_fn : callable(y_true, y_score) -> float
    n_boot : int
        Number of bootstrap replicates (default 1000).
    alpha : float
        Coverage probability (default 0.95 for 95% CI).
    seed : int
        Base random seed; each replicate gets its own seed for reproducibility.
    return_scores : bool
        If True, also return the sorted array of bootstrapped scores.
    num_workers : int, optional
        Parallelise replicates across this many processes via
        pathos.multiprocessing.

    Returns
    -------
    (lower, upper) : tuple of float
        Or ((lower, upper), scores) when return_scores=True.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    seeds = range(seed, seed + n_boot)

    if num_workers:
        from pathos.multiprocessing import ProcessingPool as Pool

        fn = partial(
            _bootstrap_replicate, score_fn=metric_fn, y_true=y_true, y_score=y_score
        )
        with Pool(num_workers) as pool:
            raw = list(pool.imap(fn, seeds))
    else:
        raw = [_bootstrap_replicate(s, metric_fn, y_true, y_score) for s in seeds]

    scores = np.array([s for s in raw if s is not None])
    scores.sort()

    sided = (1 - alpha) / 2
    n = len(scores)
    lo = float(scores[int(sided * n)])
    hi = float(scores[int((1 - sided) * n)])

    return ((lo, hi), scores) if return_scores else (lo, hi)


def compute_bootstrap_scores(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: Optional[float] = None,
    metrics: Optional[List[str]] = None,
    n_boot: int = 1000,
    alpha: float = 0.95,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    """Return point estimates and bootstrap CIs for a set of metrics.

    Returns
    -------
    dict mapping metric name -> (point_estimate, lower_ci, upper_ci)
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    th = threshold if threshold is not None else youden_threshold(y_true, y_score)
    point = compute_scores(y_true, y_score, threshold=th, metrics=metrics)

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_results: Dict[str, List[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s = compute_scores(y_true[idx], y_score[idx], threshold=th, metrics=metrics)
        for k, v in s.items():
            if np.isfinite(v):
                boot_results[k].append(v)

    lo = (1 - alpha) / 2 * 100
    hi = (1 + alpha) / 2 * 100
    out = {}
    for k, v in point.items():
        boots = boot_results[k]
        if boots:
            out[k] = (
                v,
                float(np.percentile(boots, lo)),
                float(np.percentile(boots, hi)),
            )
        else:
            out[k] = (v, float("nan"), float("nan"))
    return out


def _auc_variance(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """Estimate AUC and its variance using the DeLong method (structural components)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    n1, n0 = len(pos), len(neg)

    # Placement values
    v10 = np.array([np.mean(p > neg) + 0.5 * np.mean(p == neg) for p in pos])
    v01 = np.array([np.mean(n < pos) + 0.5 * np.mean(n == pos) for n in neg])

    auc = v10.mean()
    s10 = np.var(v10, ddof=1) / n1
    s01 = np.var(v01, ddof=1) / n0
    var = s10 + s01
    return auc, var


def delong_roc_test(
    y_true: np.ndarray,
    y_score_a: np.ndarray,
    y_score_b: np.ndarray,
) -> Tuple[float, float]:
    """Compare two AUROCs with DeLong's method.

    Parameters
    ----------
    y_true : array-like of int (0/1)
    y_score_a, y_score_b : array-like of float

    Returns
    -------
    (z_statistic, p_value)
    """
    y_true = np.asarray(y_true)
    auc_a, var_a = _auc_variance(y_true, np.asarray(y_score_a))
    auc_b, var_b = _auc_variance(y_true, np.asarray(y_score_b))

    # Covariance via shared structural components
    pos_a = np.asarray(y_score_a)[y_true == 1]
    neg_b = np.asarray(y_score_b)[y_true == 0]
    pos_b = np.asarray(y_score_b)[y_true == 1]
    neg_a = np.asarray(y_score_a)[y_true == 0]
    n1, n0 = len(pos_a), len(neg_a)

    v10_a = np.array([np.mean(p > neg_a) + 0.5 * np.mean(p == neg_a) for p in pos_a])
    v10_b = np.array([np.mean(p > neg_b) + 0.5 * np.mean(p == neg_b) for p in pos_b])
    v01_a = np.array([np.mean(n < pos_a) + 0.5 * np.mean(n == pos_a) for n in neg_a])
    v01_b = np.array([np.mean(n < pos_b) + 0.5 * np.mean(n == pos_b) for n in neg_b])

    cov10 = np.cov(v10_a, v10_b)[0, 1] / n1
    cov01 = np.cov(v01_a, v01_b)[0, 1] / n0
    cov = cov10 + cov01

    z = (auc_a - auc_b) / np.sqrt(max(var_a + var_b - 2 * cov, 1e-12))
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def compute_nri(
    y_true: np.ndarray,
    y_score_ref: np.ndarray,
    y_score_new: np.ndarray,
    thresholds: List[float],
) -> Tuple[float, float, float]:
    """Category-based Net Reclassification Index.

    Quantifies the net proportion of participants correctly reclassified by
    the new model relative to the reference model across predefined risk
    categories defined by thresholds.

    Parameters
    ----------
    y_true : array-like of int (0/1)
    y_score_ref : array-like of float — reference model probabilities
    y_score_new : array-like of float — new model probabilities
    thresholds : list of float
        Risk category cut-points. E.g. [0.5] creates two categories.

    Returns
    -------
    (nri, nri_events, nri_non_events)
    """
    y_true = np.asarray(y_true)
    y_score_ref = np.asarray(y_score_ref)
    y_score_new = np.asarray(y_score_new)

    cats = np.array([-np.inf] + sorted(thresholds) + [np.inf])

    def categorise(s):
        return np.digitize(s, cats[1:-1])

    cat_ref = categorise(y_score_ref)
    cat_new = categorise(y_score_new)

    # Events (VF = 1)
    ev = y_true == 1
    up_ev = np.sum((cat_new > cat_ref) & ev)
    dn_ev = np.sum((cat_new < cat_ref) & ev)
    nri_ev = (up_ev - dn_ev) / max(ev.sum(), 1)

    # Non-events (VF = 0)
    nev = y_true == 0
    up_nev = np.sum((cat_new > cat_ref) & nev)
    dn_nev = np.sum((cat_new < cat_ref) & nev)
    nri_nev = (dn_nev - up_nev) / max(nev.sum(), 1)

    nri = nri_ev + nri_nev
    return float(nri), float(nri_ev), float(nri_nev)
