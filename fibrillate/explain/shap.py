from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

SHAP_FEATURE_NAME_MAP: Dict[str, str] = {
    "J_point_40ms_DIII": "J-point + 40 ms (DIII)",
    "J_point_40ms_aVF": "J-point + 40 ms (aVF)",
    "J_point_40ms_aVL": "J-point + 40 ms (aVL)",
    "J_point_40ms_V2": "J-point + 40 ms (V2)",
    "J_point_40ms_V3": "J-point + 40 ms (V3)",
    "J_point_40ms_V4": "J-point + 40 ms (V4)",
    "J_point_40ms_V5": "J-point + 40 ms (V5)",
    "QRS_net_deflection_DIII": "QRS net deflection (DIII)",
    "QRS_net_deflection_V3": "QRS net deflection (V3)",
    "T_amplitude_abs_V5": "T-wave area (V5)",
    "T_amplitude_abs_V4": "T-wave amplitude (V4)",
    "fQRS": "fQRS",
    "PVC": "PVC",
    "TpTe": "TpTe",
    "T_axis": "T axis in the frontal plane",
    "QTc": "QTc",
}


def _apply_name_map(
    feature_names: List[str],
    name_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Replace raw feature names with display names where a mapping exists."""
    if name_map is None:
        name_map = SHAP_FEATURE_NAME_MAP
    return [name_map.get(n, n) for n in feature_names]


def compute_shap_values(
    clf: RandomForestClassifier,
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
    name_map: Optional[Dict[str, str]] = None,
) -> shap.Explanation:
    """Compute SHAP values for a fitted RandomForestClassifier.

    Uses shap.TreeExplainer (exact, no sampling) for tree ensembles.
    Returns a 3-D shap.Explanation of shape (n_samples, n_features,
    n_classes); index into the last axis with [:, :, 1] to get
    positive-class (VF) values.

    Parameters
    ----------
    clf : RandomForestClassifier
        Fitted classifier.
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix for the samples to explain.
    feature_names : list of str, optional
        Raw column names (passed to the Explainer for display).
    name_map : dict, optional
        Override mapping from raw name → display name. Uses
        SHAP_FEATURE_NAME_MAP by default.

    Returns
    -------
    shap.Explanation
    """
    display_names = (
        _apply_name_map(feature_names, name_map) if feature_names is not None else None
    )
    explainer = shap.Explainer(clf, feature_names=display_names)
    return explainer(X)


def plot_shap_beeswarm(
    shap_values: shap.Explanation,
    max_display: int = 15,
    class_index: int = 1,
    ax: Optional[plt.Axes] = None,
    show: bool = False,
    **kwargs,
) -> plt.Axes:
    """Draw a SHAP beeswarm plot for one output class.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output of compute_shap_values — shape (n, f, c).
    max_display : int
        Maximum number of features to show (ordered by mean |SHAP|).
    class_index : int
        Which output class to plot (default 1 = VF positive class).
    ax : plt.Axes, optional
        Axes to draw on. Creates a new figure if None.
    show : bool
        Call plt.show() after drawing.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    plt.sca(ax)
    shap.plots.beeswarm(
        shap_values[:, :, class_index],
        max_display=max_display,
        group_remaining_features=False,
        show=False,
        **kwargs,
    )

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    if show:
        plt.show()
    return ax


def plot_shap_bar(
    shap_values: shap.Explanation,
    max_display: int = 15,
    class_index: int = 1,
    ax: Optional[plt.Axes] = None,
    show: bool = False,
) -> plt.Axes:
    """Draw a mean absolute SHAP value bar chart.

    Parameters
    ----------
    shap_values : shap.Explanation
        Output of compute_shap_values — shape (n, f, c).
    max_display : int
    class_index : int
        Output class (default 1 = VF positive class).
    ax : plt.Axes, optional
    show : bool

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    plt.sca(ax)
    shap.plots.bar(
        shap_values[:, :, class_index],
        max_display=max_display,
        show=False,
    )

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    if show:
        plt.show()
    return ax


def shap_importance_table(
    shap_values: shap.Explanation,
    class_index: int = 1,
) -> pd.DataFrame:
    """Return mean absolute SHAP values as a sorted DataFrame.

    Parameters
    ----------
    shap_values : shap.Explanation — shape (n, f, c)
    class_index : int

    Returns
    -------
    pd.DataFrame with columns ['feature', 'mean_abs_shap'], sorted descending.
    """
    sv = shap_values[:, :, class_index]
    mean_abs = np.abs(sv.values).mean(axis=0)
    names = (
        sv.feature_names
        if sv.feature_names is not None
        else [f"feat_{i}" for i in range(len(mean_abs))]
    )
    return (
        pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
