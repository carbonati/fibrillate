from typing import List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics as sk_metrics

from fibrillate.evaluation.metrics import compute_bootstrap_ci


def draw_roc(
    y_true: Union[np.ndarray, List[float]],
    y_pred: Union[np.ndarray, List[float]],
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    color: Optional[str] = None,
    lw: float = 2,
    alpha: Optional[float] = None,
    **kwargs,
) -> plt.Axes:
    """Draw a single ROC curve onto an axes.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels (0/1).
    y_pred : array-like
        Predicted probabilities for the positive class.
    ax : plt.Axes, optional
        Target axes. Creates a new axes if None.
    label : str, optional
        Prefix for the legend entry. AUROC is always appended.
    color : str, optional
        Line colour.
    lw : float
        Line width (default 2).
    alpha : float, optional
        CI coverage level (e.g. 0.95). When provided, bootstrap CIs are
        computed and appended to the legend entry.
    **kwargs
        Forwarded to ax.plot.

    Returns
    -------
    plt.Axes
    """
    ax = ax if ax is not None else plt.axes()
    fpr, tpr, _ = sk_metrics.roc_curve(y_true, y_pred, drop_intermediate=False)
    auc_score = sk_metrics.auc(fpr, tpr)

    entry = f"{label} " if label else ""
    entry += f"AUROC: {auc_score:.3f}"
    if alpha is not None:
        lo, hi = compute_bootstrap_ci(
            y_true, y_pred, metric_fn=sk_metrics.roc_auc_score, alpha=alpha
        )
        entry += f" ({lo:.3f}, {hi:.3f})"

    ax.plot(fpr, tpr, color=color, label=entry, lw=lw, **kwargs)
    return ax


def plot_roc(
    y_true: Union[np.ndarray, List[float]],
    y_pred: Union[np.ndarray, List[float]],
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    color: Optional[str] = None,
    alpha: Optional[float] = None,
    lw: float = 2,
    size: float = 12,
    show_diagonal: bool = False,
    **kwargs,
) -> plt.Axes:
    """Draw and format a complete ROC curve plot.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_pred : array-like
        Predicted probabilities.
    ax : plt.Axes, optional
    label : str, optional
        Legend prefix.
    color : str, optional
    alpha : float, optional
        Bootstrap CI coverage level.
    lw : float
        Line width.
    size : float
        Font size for axis labels and legend.
    show_diagonal : bool
        Draw the no-skill diagonal reference line.
    **kwargs
        Forwarded to ax.plot.

    Returns
    -------
    plt.Axes
    """
    ax = draw_roc(
        y_true, y_pred, ax=ax, label=label, color=color, lw=lw, alpha=alpha, **kwargs
    )
    if show_diagonal:
        ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.5)
    ax.set_xlabel("1 - Specificity", size=size)
    ax.set_ylabel("Sensitivity", size=size)
    ax.set_xlim(-0.005, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", prop={"size": size}, frameon=False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return ax


def draw_prc(
    y_true: Union[np.ndarray, List[float]],
    y_pred: Union[np.ndarray, List[float]],
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    color: Optional[str] = None,
    lw: float = 2,
    alpha: Optional[float] = None,
    **kwargs,
) -> plt.Axes:
    """Draw a single precision-recall curve onto an axes.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_pred : array-like
        Predicted probabilities.
    ax : plt.Axes, optional
    label : str, optional
        Legend prefix.
    color : str, optional
    lw : float
    alpha : float, optional
        Bootstrap CI coverage level.
    **kwargs
        Forwarded to ax.plot.

    Returns
    -------
    plt.Axes
    """
    ax = ax if ax is not None else plt.axes()
    precision, recall, _ = sk_metrics.precision_recall_curve(y_true, y_pred)
    ap_score = sk_metrics.average_precision_score(y_true, y_pred)

    entry = f"{label} " if label else ""
    entry += f"AUPRC: {ap_score:.3f}"
    if alpha is not None:
        lo, hi = compute_bootstrap_ci(
            y_true,
            y_pred,
            metric_fn=sk_metrics.average_precision_score,
            alpha=alpha,
        )
        entry += f" ({lo:.3f}, {hi:.3f})"

    ax.plot(recall, precision, color=color, label=entry, lw=lw, **kwargs)
    return ax


def plot_prc(
    y_true: Union[np.ndarray, List[float]],
    y_pred: Union[np.ndarray, List[float]],
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    color: Optional[str] = None,
    alpha: Optional[float] = None,
    lw: float = 2,
    size: float = 12,
    **kwargs,
) -> plt.Axes:
    """Draw and format a complete precision-recall curve plot.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_pred : array-like
        Predicted probabilities.
    ax : plt.Axes, optional
    label : str, optional
    color : str, optional
    alpha : float, optional
        Bootstrap CI coverage level.
    lw : float
    size : float
        Font size for axis labels and legend.
    **kwargs
        Forwarded to ax.plot.

    Returns
    -------
    plt.Axes
    """
    ax = draw_prc(
        y_true, y_pred, ax=ax, label=label, color=color, lw=lw, alpha=alpha, **kwargs
    )
    ax.set_xlabel("Sensitivity (recall)", size=size)
    ax.set_ylabel("PPV (precision)", size=size)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="upper right", prop={"size": size}, frameon=False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    return ax
