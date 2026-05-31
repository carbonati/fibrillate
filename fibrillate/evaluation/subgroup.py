from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn import metrics as sk_metrics

from fibrillate.evaluation.metrics import (
    compute_bootstrap_ci,
    compute_bootstrap_scores,
    compute_scores,
    youden_threshold,
)

METRIC_MAP: Dict[str, str] = {
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "ppv": "PPV",
    "npv": "NPV",
    "f1": "F1",
}

METRIC_CI_MAP: Dict[str, str] = {
    "auroc": "AUROC (95% CI)",
    "auprc": "AUPRC (95% CI)",
    "sensitivity": "Sensitivity (95% CI)",
    "specificity": "Specificity (95% CI)",
    "ppv": "PPV (95% CI)",
    "npv": "NPV (95% CI)",
    "f1": "F1 (95% CI)",
}

SUBGROUP_MAP: Dict[str, str] = {
    "age_group": "Age",
    "sex_group": "Sex",
    "HR_group": "Heart rate (bpm)",
    "QRS_group": "QRS duration (ms)",
    "QTc_group": "QTc interval (ms)",
}


def _diagnostic_or(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[float, float, float]:
    """Diagnostic odds ratio with 95% CI from a 2×2 confusion matrix.

    A 0.5 continuity correction is applied when any cell is zero.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels.
    y_pred : np.ndarray
        Binary predictions.

    Returns
    -------
    tuple of float
        (or_estimate, ci_lower, ci_upper).
    """
    tn, fp, fn, tp = sk_metrics.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    if 0 in (tp, fp, fn, tn):
        tp, fp, fn, tn = tp + 0.5, fp + 0.5, fn + 0.5, tn + 0.5

    or_val = (tp * tn) / (fp * fn)
    log_or = np.log(or_val)
    se_log_or = np.sqrt(1 / tp + 1 / fp + 1 / fn + 1 / tn)
    lo = np.exp(log_or - 1.96 * se_log_or)
    hi = np.exp(log_or + 1.96 * se_log_or)
    return float(or_val), float(lo), float(hi)


def apply_subgroup_analysis(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    threshold: Optional[float] = None,
    n_boot: int = 1000,
    alpha: float = 0.95,
) -> pd.Series:
    """Compute classification metrics and diagnostic OR for one subgroup slice.

    Parameters
    ----------
    df : pd.DataFrame
        Rows belonging to one subgroup value.
    pred_col : str
        Column containing predicted probabilities.
    target_col : str
        Column containing binary labels (0/1).
    threshold : float, optional
        Decision threshold. Uses the Youden index when None.
    n_boot : int
        Number of bootstrap replicates for confidence intervals.
    alpha : float
        CI coverage probability (default 0.95 → 95% CI).

    Returns
    -------
    pd.Series
        Keys: N, sensitivity, specificity, auroc, auroc_lo, auroc_hi, or_val, or_lo, or_hi.
    """
    y_true = df[target_col].values.astype(int)
    y_score = df[pred_col].values.astype(float)

    result: Dict = {"N": len(df)}
    nan_keys = [
        "sensitivity",
        "specificity",
        "auroc",
        "auroc_lo",
        "auroc_hi",
        "or_val",
        "or_lo",
        "or_hi",
    ]

    if len(np.unique(y_true)) < 2 or len(y_true) < 5:
        result.update(dict.fromkeys(nan_keys, float("nan")))
        return pd.Series(result)

    th = threshold if threshold is not None else youden_threshold(y_true, y_score)
    scores = compute_scores(y_true, y_score, threshold=th)
    result["sensitivity"] = scores.get("sensitivity", float("nan"))
    result["specificity"] = scores.get("specificity", float("nan"))

    (lo, hi), _ = compute_bootstrap_ci(
        y_true,
        y_score,
        metric_fn=sk_metrics.roc_auc_score,
        n_boot=n_boot,
        alpha=alpha,
        return_scores=True,
    )
    result["auroc"] = scores.get("auroc", float("nan"))
    result["auroc_lo"] = lo
    result["auroc_hi"] = hi

    y_pred = (y_score >= th).astype(int)
    or_val, or_lo, or_hi = _diagnostic_or(y_true, y_pred)
    result["or_val"] = or_val
    result["or_lo"] = or_lo
    result["or_hi"] = or_hi

    return pd.Series(result)


def _get_subgroup_scores(
    df: pd.DataFrame,
    subgroup_col: str,
    pred_col: str,
    target_col: str,
    metrics: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    n_boot: int = 1000,
    alpha: float = 0.95,
) -> pd.DataFrame:
    """Compute metrics with CIs for every level of one subgroup column.

    Parameters
    ----------
    df : pd.DataFrame
    subgroup_col : str
        Column in df to stratify by.
    pred_col : str
        Predicted probability column.
    target_col : str
        Binary label column.
    metrics : list of str, optional
        Metrics to compute.  Defaults to all in compute_scores.
    threshold : float, optional
        Shared decision threshold.  Youden per subgroup when None.
    n_boot : int
        Bootstrap replicates.
    alpha : float
        CI coverage probability.

    Returns
    -------
    pd.DataFrame
        MultiIndex (subgroup_col, group_value) with one row per level.
    """
    metrics = metrics or ["auroc", "sensitivity", "specificity", "ppv", "npv", "f1"]
    rows = []

    for group_val, group_df in df.groupby(subgroup_col, observed=True):
        y_true = group_df[target_col].values.astype(int)
        y_score = group_df[pred_col].values.astype(float)

        row: Dict = {"subgroup": subgroup_col, "group": group_val, "N": len(group_df)}

        if len(np.unique(y_true)) < 2 or len(y_true) < 5:
            for m in metrics:
                row[m] = float("nan")
                row[f"{m}_lo"] = float("nan")
                row[f"{m}_hi"] = float("nan")
            rows.append(row)
            continue

        th = threshold if threshold is not None else youden_threshold(y_true, y_score)
        boot = compute_bootstrap_scores(
            y_true,
            y_score,
            threshold=th,
            metrics=metrics,
            n_boot=n_boot,
            alpha=alpha,
        )

        for m in metrics:
            if m in boot:
                est, lo, hi = boot[m]
                row[m] = est
                row[f"{m}_lo"] = lo
                row[f"{m}_hi"] = hi
            else:
                row[m] = float("nan")
                row[f"{m}_lo"] = float("nan")
                row[f"{m}_hi"] = float("nan")

        rows.append(row)

    return pd.DataFrame(rows).set_index(["subgroup", "group"])


def get_subgroup_scores(
    df: pd.DataFrame,
    subgroup_cols: List[str],
    pred_col: str,
    target_col: str,
    metrics: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    n_boot: int = 1000,
    alpha: float = 0.95,
) -> pd.DataFrame:
    """Compute subgroup metrics for a list of stratification columns.

    Parameters
    ----------
    df : pd.DataFrame
    subgroup_cols : list of str
        Columns to stratify by (e.g. ["age_group", "sex_group"]).
    pred_col : str
        Predicted probability column.
    target_col : str
        Binary label column.
    metrics : list of str, optional
        Metrics to compute.
    threshold : float, optional
        Shared decision threshold.  Youden per subgroup when None.
    n_boot : int
        Bootstrap replicates for CIs.
    alpha : float
        CI coverage probability.

    Returns
    -------
    pd.DataFrame
        MultiIndex (subgroup_col, group_value) with point estimates and
        lower/upper CI bounds for each metric.
    """
    frames = [
        _get_subgroup_scores(
            df,
            col,
            pred_col,
            target_col,
            metrics=metrics,
            threshold=threshold,
            n_boot=n_boot,
            alpha=alpha,
        )
        for col in subgroup_cols
    ]
    return pd.concat(frames)


def format_subgroup_table(
    df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    alpha: float = 0.95,
) -> pd.DataFrame:
    """Format subgroup scores into "est (lo–hi)" display strings.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`get_subgroup_scores`.
    metrics : list of str, optional
        Metrics to format.  Defaults to all detected in METRIC_MAP.
    alpha : float
        CI coverage level used for column headers.

    Returns
    -------
    pd.DataFrame
        String-valued columns named via METRIC_CI_MAP, plus an N column.
        The subgroup index levels are renamed via SUBGROUP_MAP.
    """
    metrics = metrics or [m for m in METRIC_MAP if m in df.columns]
    ci_pct = int(alpha * 100)

    formatted = pd.DataFrame(index=df.index)
    formatted["N"] = df["N"].astype(int) if "N" in df.columns else float("nan")

    for m in metrics:
        if m not in df.columns:
            continue
        col_label = METRIC_CI_MAP.get(m, f"{m} ({ci_pct}% CI)")
        rows = []
        for _, row in df.iterrows():
            est = row.get(m, float("nan"))
            lo = row.get(f"{m}_lo", float("nan"))
            hi = row.get(f"{m}_hi", float("nan"))
            if np.isnan(est):
                rows.append("—")
            elif np.isnan(lo) or np.isnan(hi):
                rows.append(f"{est:.3f}")
            else:
                rows.append(f"{est:.3f} ({lo:.3f}–{hi:.3f})")
        formatted[col_label] = rows

    if isinstance(formatted.index, pd.MultiIndex):
        formatted.index = formatted.index.set_levels(
            [
                [SUBGROUP_MAP.get(v, v) for v in formatted.index.levels[0]],
                formatted.index.levels[1],
            ]
        )

    return formatted
