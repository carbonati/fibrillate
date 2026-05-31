import ast
from typing import Dict, List

import numpy as np
import pandas as pd

# Reference label lists — used by make_pretrain_splits to build a comprehensive
# cohort CSV and by parsers below.  Training configs define the active subset.
ECG_FINDING_LABELS: List[str] = [
    "ABNORMAL_ECG",
    "AF",
    "AFL",
    "AVB1",
    "AXIS_LEFT",
    "AXIS_RIGHT",
    "BORDERLINE_ECG",
    "EAR",
    "EARLY_REPOL",
    "ILBBB",
    "IRBBB",
    "IVCD",
    "JR",
    "LAFB",
    "LBBB",
    "LQRSV",
    "LVH",
    "MI_ACUTE",
    "MI_INDETERMINATE",
    "MI_OLD",
    "NORMAL_ECG",
    "NST_ABN",
    "PERICARDITIS",
    "PM_A",
    "PM_V",
    "PRWP",
    "PR_SHORT",
    "PSVC",
    "PVC",
    "P_ABN",
    "QT_LONG",
    "RBBB",
    "RVH",
    "SINUS_ARRHYTHM",
    "SINUS_BRADY",
    "SINUS_NORMAL",
    "SINUS_TACHY",
    "STD",
    "STE",
    "T_ABN",
    "VT",
]

MORTALITY_LABELS: List[str] = ["mortality_30d"]

DEMOGRAPHIC_LABELS: List[str] = ["age_std", "is_male"]


def get_all_target_names() -> List[str]:
    """Return all possible pretraining target column names.

    Used by make_pretrain_splits to ensure the cohort CSV contains every
    column that any training config might reference.
    """
    return DEMOGRAPHIC_LABELS + ECG_FINDING_LABELS + MORTALITY_LABELS


def compute_mortality_30d(
    days_to_mortality: "pd.Series",
    days_to_last_follow_up: "pd.Series",
) -> "pd.Series":
    """Compute 30-day all-cause mortality label.

    Rules
    -----
    1  — died within 30 days (days_to_mortality < 30)
    0  — survived past 30 days AND follow-up extends past 30 days
         (days_to_mortality > 30 AND days_to_last_follow_up > 30)
    NaN — otherwise (censored before 30 days or no mortality/follow-up data)
    """
    died_30d = days_to_mortality < 30
    survived_30d = (days_to_mortality > 30) & (days_to_last_follow_up > 30)
    no_mortality_but_followup = days_to_mortality.isna() & (days_to_last_follow_up > 30)

    label = pd.Series(np.nan, index=days_to_mortality.index, dtype="float32")
    label[died_30d.fillna(False)] = 1.0
    label[survived_30d.fillna(False) | no_mortality_but_followup.fillna(False)] = 0.0
    return label


def prepare_cohort(df: "pd.DataFrame") -> "pd.DataFrame":
    """Compute derived label columns and ensure all target columns exist.

    Computes:
    - ``age_std``: standardised age, (age - 60) / 18
    - ``mortality_30d``: 30-day mortality label (see compute_mortality_30d)

    Missing label columns are added as NaN columns so every row in a
    multi-dataset cohort carries the same schema regardless of source.

    Parameters
    ----------
    df : pd.DataFrame
        Raw cohort from a single dataset cohort.csv.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()

    if "age" in df.columns:
        df["age_std"] = ((df["age"] - 60) / 18).astype("float32")
    else:
        df["age_std"] = np.nan

    if "days_to_mortality" in df.columns and "days_to_last_follow_up" in df.columns:
        df["mortality_30d"] = compute_mortality_30d(
            df["days_to_mortality"], df["days_to_last_follow_up"]
        )
    else:
        df["mortality_30d"] = np.nan

    all_targets = get_all_target_names()
    for col in all_targets:
        if col not in df.columns:
            df[col] = np.nan

    return df


_PTBXL_STATEMENT_MAP: Dict[str, List[str]] = {
    "AF": ["AFIB"],
    "AFL": ["AFLT"],
    "AVB1": ["1AVB", "LPR"],
    "AVB2": ["2AVB"],
    "AVB3": ["3AVB"],
    "ILBBB": ["ILBBB"],
    "IRBBB": ["IRBBB"],
    "IVCD": ["IVCD"],
    "LAFB": ["LAFB"],
    "LBBB": ["CLBBB"],
    "LPFB": ["LPFB"],
    "LQRSV": ["LVOLT"],
    "LVH": ["LVH", "VCLVH"],
    "MI_ACUTE": ["AMI", "ALMI", "ASMI", "ILMI", "IMI", "IPLMI", "IPMI", "LMI", "PMI"],
    "NORMAL_ECG": ["NORM"],
    "NST_ABN": ["ISC_", "LOWT", "NST_", "NT_", "STE_"],
    "P_ABN": ["LAO/LAE", "RAO/RAE"],
    "PSVC": ["PAC"],
    "PVC": ["PVC"],
    "QT_LONG": ["LNGQT"],
    "RBBB": ["CRBBB"],
    "RVH": ["RVH"],
    "SINUS_ARRHYTHMIA": ["SARRH"],
    "SINUS_BRADY": ["SBRAD"],
    "SINUS_NORMAL": ["SR"],
    "SINUS_TACHY": ["STACH"],
    "STD": ["STD_"],
    "SVT": ["PSVT", "SVARR", "SVTAC"],
    "T_ABN": [
        "ANEUR",
        "INJAL",
        "INVT",
        "ISCAL",
        "ISCAS",
        "ISCAN",
        "ISCLA",
        "ISCIN",
        "INJAS",
        "INJIL",
        "INJIN",
        "INJLA",
        "ISCIL",
        "STD_",
        "TAB_",
    ],
    "WPW": ["WPW"],
}

_CODE15_LABEL_MAP: Dict[str, str] = {
    "AF": "AF",
    "AVB1": "1dAVb",
    "LBBB": "LBBB",
    "RBBB": "RBBB",
    "SINUS_BRADY": "SB",
    "SINUS_TACHY": "ST",
}


def parse_code15_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Parse CODE-15% exam labels into canonical ECG finding names.

    Parameters
    ----------
    df : pd.DataFrame
        exams.csv indexed by exam_id.  Expected columns: 1dAVb,
        RBBB, LBBB, SB, ST, AF, timey, death.

    Returns
    -------
    pd.DataFrame
        One binary float column per finding in _CODE15_LABEL_MAP, plus
        days_to_mortality (timey where death is true, else NaN)
        and days_to_last_follow_up (always timey).
    """
    labels: Dict[str, np.ndarray] = {}
    for canonical, src_col in _CODE15_LABEL_MAP.items():
        labels[canonical] = (
            df[src_col].astype(float).values
            if src_col in df.columns
            else np.full(len(df), np.nan)
        )

    df_labels = pd.DataFrame(labels, index=df.index)

    if "timey" in df.columns and "death" in df.columns:
        df_labels["days_to_mortality"] = df["timey"].where(
            df["death"].astype("boolean").fillna(False)
        )
        df_labels["days_to_last_follow_up"] = df["timey"]

    return df_labels


def parse_ptbxl_labels(
    df: pd.DataFrame, scp_codes_col: str = "scp_codes"
) -> pd.DataFrame:
    """Parse PTB-XL SCP diagnostic codes into binary finding labels.

    Parameters
    ----------
    df : pd.DataFrame
        PTB-XL metadata with a scp_codes column containing a dict
        (or dict-like string) mapping SCP code → likelihood score.
    scp_codes_col : str
        Column with SCP codes (default "scp_codes").

    Returns
    -------
    pd.DataFrame
        Same index as df.  One binary float column per finding in
        _PTBXL_STATEMENT_MAP.
    """

    def _parse_codes(raw) -> dict:
        if isinstance(raw, dict):
            return raw
        try:
            return ast.literal_eval(raw)
        except Exception:
            return {}

    codes_series = df[scp_codes_col].apply(_parse_codes)

    labels: Dict[str, np.ndarray] = {
        f: np.zeros(len(df), dtype=float) for f in _PTBXL_STATEMENT_MAP
    }
    for i, codes in enumerate(codes_series):
        for finding, scp_list in _PTBXL_STATEMENT_MAP.items():
            if any(c in codes for c in scp_list):
                labels[finding][i] = 1.0

    return pd.DataFrame(labels, index=df.index)
