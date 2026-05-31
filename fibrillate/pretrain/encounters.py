import logging
from functools import reduce
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def get_last_event_dt(
    filepath: Path,
    date_col: str,
    batch_size: int = 10000,
    rename_colname: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Return a DataFrame with the most recent event date per subject_id.

    Reads in chunks to handle large tables (e.g. labevents). Returns None
    when the file doesn't exist or the date column is absent.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        logger.debug("Skipping missing file: %s", filepath)
        return None
    try:
        chunks = pd.read_csv(
            filepath,
            usecols=["subject_id", date_col],
            parse_dates=[date_col],
            chunksize=batch_size,
            low_memory=False,
        )
        per_chunk = [chunk.groupby("subject_id")[date_col].max() for chunk in chunks]
    except ValueError:
        logger.warning(
            "Column '%s' not found in %s — skipping", date_col, filepath.name
        )
        return None
    if not per_chunk:
        return None
    col = rename_colname or date_col
    df = pd.concat(per_chunk).groupby("subject_id").max().rename(col).reset_index()
    logger.info("  loaded %s[%s]: %d subjects", filepath.name, date_col, len(df))
    return df


def get_inpatient_encounters(
    hosp_dir: Path,
    ecg_record_list_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Last event date per subject for inpatient tables.

    Sources: admissions, hcpcsevents, pharmacy, poe, prescriptions, patients (dod).
    Optionally includes the ECG record list as an additional inpatient event.
    """
    hosp_dir = Path(hosp_dir)
    sources = [
        (hosp_dir / "admissions.csv.gz", "admittime", "last_admission_dt"),
        (hosp_dir / "admissions.csv.gz", "dischtime", "last_discharge_dt"),
        (hosp_dir / "hcpcsevents.csv.gz", "chartdate", "last_hcpcs_date"),
        (hosp_dir / "pharmacy.csv.gz", "stoptime", "last_pharmacy_dt"),
        (hosp_dir / "poe.csv.gz", "ordertime", "last_poe_dt"),
        (hosp_dir / "prescriptions.csv.gz", "stoptime", "last_prescription_dt"),
        (hosp_dir / "patients.csv.gz", "dod", "date_of_death"),
    ]
    if ecg_record_list_path is not None:
        sources.append((Path(ecg_record_list_path), "ecg_time", "last_ecg_dt"))

    dfs = [get_last_event_dt(fp, col, rename_colname=name) for fp, col, name in sources]
    dfs = [df for df in dfs if df is not None]
    if not dfs:
        return pd.DataFrame(columns=["subject_id"])

    df_inpatient = reduce(
        lambda a, b: pd.merge(a, b, on="subject_id", how="outer"), dfs
    )
    date_cols = [c for c in df_inpatient.columns if c != "subject_id"]
    df_inpatient = df_inpatient.astype({c: "datetime64[ns]" for c in date_cols})
    df_inpatient = df_inpatient.loc[df_inpatient[date_cols].notnull().any(axis=1)]
    return df_inpatient


def get_outpatient_encounters(
    hosp_dir: Path,
    edstays_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Last event date per subject for outpatient tables.

    Sources: microbiologyevents, labevents, emar, omr.
    Optionally includes MIMIC-IV-ED edstays (intime, outtime).
    Adds summary columns last_outpatient_dt and last_outpatient_event.
    """
    hosp_dir = Path(hosp_dir)
    sources = [
        (
            hosp_dir / "microbiologyevents.csv.gz",
            "charttime",
            "last_microbiologyevent_dt",
        ),
        (hosp_dir / "labevents.csv.gz", "charttime", "last_labevent_dt"),
        (hosp_dir / "emar.csv.gz", "charttime", "last_emar_dt"),
        (hosp_dir / "omr.csv.gz", "chartdate", "last_omr_date"),
    ]
    if edstays_path is not None:
        edstays_path = Path(edstays_path)
        sources.append((edstays_path, "intime", "last_ed_in_dt"))
        sources.append((edstays_path, "outtime", "last_ed_out_dt"))

    dfs = [get_last_event_dt(fp, col, rename_colname=name) for fp, col, name in sources]
    dfs = [df for df in dfs if df is not None]
    if not dfs:
        return pd.DataFrame(columns=["subject_id"])

    df_outpatient = reduce(
        lambda a, b: pd.merge(a, b, on="subject_id", how="outer"), dfs
    )
    date_cols = [c for c in df_outpatient.columns if c != "subject_id"]
    df_outpatient = df_outpatient.astype({c: "datetime64[ns]" for c in date_cols})
    df_outpatient = df_outpatient.loc[df_outpatient[date_cols].notnull().any(axis=1)]
    df_outpatient["last_outpatient_dt"] = df_outpatient[date_cols].max(
        axis=1, skipna=True
    )
    df_outpatient["last_outpatient_event"] = df_outpatient[date_cols].idxmax(
        axis=1, skipna=True
    )
    return df_outpatient


def get_mimic_encounters(
    hosp_dir: Path,
    edstays_path: Optional[Path] = None,
    ecg_record_list_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Build a per-subject encounter table from MIMIC-IV clinical tables.

    Combines inpatient and outpatient event sources and computes
    last_encounter_dt (the most recent event across all sources) and
    last_encounter_event (which column it came from).

    Parameters
    ----------
    hosp_dir : Path
        MIMIC-IV hosp module directory.
    edstays_path : Path, optional
        Path to MIMIC-IV-ED edstays.csv.gz for ED visit times.
    ecg_record_list_path : Path, optional
        Path to MIMIC-IV-ECG record_list.csv for ECG acquisition times.

    Returns
    -------
    pd.DataFrame
        One row per subject with individual last-date columns and summary
        columns last_encounter_dt / last_encounter_event.
    """
    logger.info("Building inpatient encounter table from %s", hosp_dir)
    df_inpatient = get_inpatient_encounters(
        hosp_dir, ecg_record_list_path=ecg_record_list_path
    )

    logger.info("Building outpatient encounter table from %s", hosp_dir)
    df_outpatient = get_outpatient_encounters(hosp_dir, edstays_path=edstays_path)

    df = pd.merge(df_inpatient, df_outpatient, on="subject_id", how="outer")

    inpatient_date_cols = [c for c in df_inpatient.columns if c != "subject_id"]
    outpatient_source_cols = [
        c
        for c in df_outpatient.columns
        if c not in ("subject_id", "last_outpatient_dt", "last_outpatient_event")
    ]
    date_cols = [
        c for c in inpatient_date_cols + outpatient_source_cols if c in df.columns
    ]

    df = df.loc[df[date_cols].notnull().any(axis=1)].reset_index(drop=True)
    df["last_encounter_dt"] = df[date_cols].max(axis=1, skipna=True)
    df["last_encounter_event"] = df[date_cols].idxmax(axis=1, skipna=True)

    logger.info("get_mimic_encounters: %d subjects with an encounter record", len(df))
    return df
