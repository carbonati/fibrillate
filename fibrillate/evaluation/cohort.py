from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

_PHYSIO_FILTERS = {
    "HR": (30, 300),
    "QRS": (40, 300),
    "QT": (100, 800),
    "QTc": (200, 800),
    "PR": (80, 500),
}


def _apply_physio_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Retain rows whose ECG interval measurements fall within physiologic ranges.

    Parameters
    ----------
    df : pd.DataFrame
        Cohort table.  Any of HR, QRS, QT, QTc, PR present in df are
        filtered; missing columns are ignored.

    Returns
    -------
    pd.DataFrame
        Filtered subset of df.
    """
    mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in _PHYSIO_FILTERS.items():
        if col in df.columns:
            mask &= df[col].between(lo, hi)
    return df[mask]


def get_territory(x: pd.Series, prefix: str = "MI_ACUTE_") -> str:
    """Map binary MI territory flag columns to a descriptive territory string.

    Parameters
    ----------
    x : pd.Series
        Row from the cohort DataFrame.
    prefix : str
        Column prefix that identifies territory flags (default "MI_ACUTE_").

    Returns
    -------
    str
        Territory description (e.g. "inferior", "inferolateral").
        Returns "none" when no flags are set.
    """
    cols = [c for c in x.index if c.startswith(prefix) and x[c] == 1]
    names = [c.replace(prefix, "").lower() for c in cols]

    if not names:
        return "none"

    territory_map = {
        "inferior": "inferior",
        "anterior": "anterior",
        "lateral": "lateral",
        "posterior": "posterior",
        "septal": "septal",
        "right_ventricular": "right ventricular",
    }
    mapped = [territory_map.get(n, n) for n in names]

    if len(mapped) == 1:
        return mapped[0]
    if {"inferior", "anterior"} <= set(mapped):
        return "inferoanterior"
    if {"inferior", "lateral"} <= set(mapped):
        return "inferolateral"
    if {"anterior", "lateral"} <= set(mapped):
        return "anterolateral"
    return "/".join(sorted(mapped))


def get_st_territory(x: pd.Series, prefix: str = "ST_") -> str:
    """Map binary ST flag columns to a territory string.

    Parameters
    ----------
    x : pd.Series
        Row from the cohort DataFrame.
    prefix : str
        Column prefix for ST flags (default "ST_").

    Returns
    -------
    str
    """
    return get_territory(x, prefix=prefix)


def get_territory_with_annotation(x: pd.Series) -> str:
    """Combine MI territory flags with a free-text annotation column.

    Parameters
    ----------
    x : pd.Series
        Row with MI flag columns and optionally territory_annotation.

    Returns
    -------
    str
        Territory string, optionally suffixed with the annotation in
        parentheses.
    """
    territory = get_territory(x)
    annotation = x.get("territory_annotation", "")
    if annotation and territory == "none":
        return str(annotation)
    if annotation:
        return f"{territory} ({annotation})"
    return territory


def cohort_summary(
    df: pd.DataFrame,
    target_names: Optional[List[str]] = None,
) -> pd.Series:
    """Compute cohort baseline characteristics in manuscript format.

    Continuous variables are reported as mean ± SD; categorical variables
    as N (%).  Physiologic-range filters are applied to HR, QRS, QT, QTc, and PR before computing ECG interval summaries.

    Parameters
    ----------
    df : pd.DataFrame
        One row per patient/record.
    target_names : list of str, optional
        Additional binary columns whose N (%) counts should be included.

    Returns
    -------
    pd.Series
        String-valued entries indexed by display label.
    """
    df_ecg = _apply_physio_filters(df)
    out: Dict[str, str] = {}

    out["N"] = str(len(df))

    if "age" in df.columns:
        out["Age (years)"] = f"{df['age'].mean():.1f} ± {df['age'].std():.1f}"

    if "sex" in df.columns:
        male = (df["sex"].str.lower() == "m").sum()
        out["Male sex"] = f"{male} ({100 * male / len(df):.1f}%)"

    for col, label in [
        ("HR", "Heart rate (bpm)"),
        ("PR", "PR interval (ms)"),
        ("QRS", "QRS duration (ms)"),
        ("QT", "QT interval (ms)"),
        ("QTc", "QTc interval (ms)"),
    ]:
        if col in df_ecg.columns:
            out[label] = (
                f"{df_ecg[col].mean():.1f} ± {df_ecg[col].std():.1f}"
                f" (n={df_ecg[col].notna().sum()})"
            )

    binary_cols = {
        "afib": "Atrial fibrillation",
        "aflutter": "Atrial flutter",
        "paced": "Paced rhythm",
        "lbbb": "LBBB",
        "rbbb": "RBBB",
        "lvh": "LVH",
        "st_elevation": "ST elevation",
        "st_depression": "ST depression",
    }
    for col, label in binary_cols.items():
        if col in df.columns:
            n = df[col].sum()
            out[label] = f"{int(n)} ({100 * n / len(df):.1f}%)"

    if target_names:
        for t in target_names:
            if t in df.columns:
                n = df[t].sum()
                out[t] = f"{int(n)} ({100 * n / len(df):.1f}%)"

    return pd.Series(out)


def get_continuous_pval(
    a: pd.Series,
    b: pd.Series,
    min_pval: float = 0.001,
) -> Union[float, str]:
    """Two-sample Welch t-test p-value.

    Parameters
    ----------
    a, b : pd.Series
        Numeric values for the two groups.  NaN values are dropped.
    min_pval : float
        P-values below this threshold are returned as the string
        "<{min_pval}" (default 0.001).

    Returns
    -------
    float or str
        Rounded p-value, or "<0.001" (or similar) when very small.
    """
    a = a.dropna()
    b = b.dropna()
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    _, p = stats.ttest_ind(a, b, equal_var=False)
    if p < min_pval:
        return f"<{min_pval}"
    return round(float(p), 3)


def get_categorical_pval(
    a: pd.Series,
    b: pd.Series,
    min_pval: float = 0.001,
) -> Union[float, str]:
    """Chi-squared p-value for a categorical variable across two groups.

    Parameters
    ----------
    a, b : pd.Series
        Categorical values for the two groups.  NaN values are dropped.
    min_pval : float
        P-values below this threshold are returned as the string
        "<{min_pval}" (default 0.001).

    Returns
    -------
    float or str
    """
    all_cats = pd.concat([a, b]).dropna().unique()
    table = np.array(
        [
            [(a == cat).sum() for cat in all_cats],
            [(b == cat).sum() for cat in all_cats],
        ]
    )
    if table.sum() == 0 or table.shape[1] < 2:
        return float("nan")
    _, p, _, _ = stats.chi2_contingency(table)
    if p < min_pval:
        return f"<{min_pval}"
    return round(float(p), 3)


def get_summary_pval(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    continuous_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
    min_pval: float = 0.001,
) -> Dict[str, Union[float, str]]:
    """Compute p-values for all shared columns in a two-group comparison.

    Parameters
    ----------
    df_a, df_b : pd.DataFrame
        The two groups to compare.
    continuous_cols : list of str, optional
        Columns to test with Welch t-test. Auto-detected from numeric dtypes
        when None.
    categorical_cols : list of str, optional
        Columns to test with chi-squared. Auto-detected from bool/object/
        category dtypes when None.
    min_pval : float
        Threshold below which p-values are formatted as strings.

    Returns
    -------
    dict mapping column name -> p-value (float or string)
    """
    shared = [c for c in df_a.columns if c in df_b.columns]

    if continuous_cols is None:
        continuous_cols = [c for c in shared if pd.api.types.is_numeric_dtype(df_a[c])]
    if categorical_cols is None:
        categorical_cols = [
            c
            for c in shared
            if pd.api.types.is_bool_dtype(df_a[c])
            or pd.api.types.is_object_dtype(df_a[c])
            or str(df_a[c].dtype) == "category"
        ]

    pvals: Dict[str, Union[float, str]] = {}
    for col in continuous_cols:
        pvals[col] = get_continuous_pval(df_a[col], df_b[col], min_pval=min_pval)
    for col in categorical_cols:
        pvals[col] = get_categorical_pval(df_a[col], df_b[col], min_pval=min_pval)
    return pvals


def add_subgroup_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add standard subgroup stratification columns used in the manuscript.

    Added columns and cut-points
    ----------------------------
    * age_group  — [17, 65) → "18-65", [65, 100] → "≥65"
    * sex_group  — "M" → "Male", "F" → "Female"
    * HR_group   — [0, 60) → "<60", [60, 300] → "≥60"
    * QRS_group  — [0, 120) → "<120", [120, 300] → "≥120"
    * QTc_group  — [0, 440) → "<440", [440, 650] → "≥440"

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Copy of df with the new categorical columns appended where the
        corresponding source column is present.
    """
    df = df.copy()

    if "age" in df.columns:
        df["age_group"] = pd.cut(df["age"], bins=[17, 65, 100], labels=["18-65", "≥65"])

    if "sex" in df.columns:
        df["sex_group"] = pd.Categorical(
            df["sex"].str.upper().map({"M": "Male", "F": "Female"})
        )

    if "HR" in df.columns:
        df["HR_group"] = pd.cut(df["HR"], bins=[0, 60, 300], labels=["<60", "≥60"])

    if "QRS" in df.columns:
        df["QRS_group"] = pd.cut(df["QRS"], bins=[0, 120, 300], labels=["<120", "≥120"])

    if "QTc" in df.columns:
        df["QTc_group"] = pd.cut(df["QTc"], bins=[0, 440, 650], labels=["<440", "≥440"])

    return df
