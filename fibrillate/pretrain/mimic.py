import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# canonical label → human-readable description
MIMIC_ABNORMALITY_NAME_MAP: Dict[str, str] = {
    "ABNORMAL_ECG": "Abnormal ECG",
    "AF": "Atrial fibrillation",
    "AFL": "Atrial flutter",
    "AF_AFL_ATACHY": "Atrial fibrillation, flutter or atrial tachycardia",
    "AIVR": "Accelerated idioventricular rhythm",
    "ARTIFACT": "Artifact",
    "ATACHY": "Atrial tachycardia",
    "AV_2TO1": "2:1 AV block",
    "AVB1": "First-degree AV block",
    "AVB2": "Second-degree AV block",
    "AVB3": "Complete heart block",
    "AXIS_LEFT": "Left axis deviation",
    "AXIS_RIGHT": "Right axis deviation",
    "BORDERLINE_ECG": "Borderline ECG",
    "EAR": "Ectopic atrial rhythm",
    "EARLY_REPOL": "Early repolarization",
    "IRBBB": "Incomplete right bundle branch block",
    "ILBBB": "Incomplete left bundle branch block",
    "IVCD": "Idioventricular rhythm",
    "JR": "Junctional (escape) rhythm",
    "LAFB": "Left anterior fascicular block",
    "LBBB": "Left bundle branch block",
    "LEAD_REVERSAL": "Lead reversal",
    "LPFB": "Left posterior fascicular block",
    "LVH": "Left ventricular hypertrophy",
    "LQRSV": "Low QRS voltage",
    "MI_ACUTE": "Acute myocardial infarction",
    "MI_INDETERMINATE": "MI of indeterminate age",
    "MI_OLD": "Old myocardial infarction",
    "NORMAL_ECG": "Normal ECG",
    "NST_ABN": "Non-specific ST-T abnormality",
    "P_ABN": "P wave abnormality",
    "PERICARDITIS": "Pericarditis",
    "PM": "Pacemaker",
    "PM_A": "Atrial pacemaker",
    "PM_V": "Ventricular pacemaker",
    "POOR_QUALITY": "Poor quality ECG",
    "PR_SHORT": "Short PR",
    "PSVC": "Premature supraventricular complex(es)",
    "PVC": "Premature ventricular complex(es)",
    "QT_LONG": "QTc prolongation",
    "QT_SHORT": "Short QTc",
    "RBBB": "Right bundle branch block",
    "PRWP": "Poor R-wave progression",
    "RVH": "Right ventricular hypertrophy",
    "SND": "Sinus node dysfunction, SA block or sinus arrest",
    "SINUS_ARRHYTHM": "Sinus arrhythmia",
    "SINUS_NORMAL": "Normal sinus rhythm",
    "SINUS_BRADY": "Sinus bradycardia",
    "SINUS_TACHY": "Sinus tachycardia",
    "STD": "ST depression",
    "STE": "ST elevation",
    "SVT": "Supraventricular tachycardia",
    "T_ABN": "ST-T abnormality",
    "VT": "Ventricular tachycardia",
    "WAPM": "Wandering pacemaker",
    "WCT": "Wide complex tachycardia",
    "WPW": "WPW - Ventricular preexcitation",
}

# patterns matched case-insensitively against all concatenated statement text for a study
MIMIC_LABEL_PATTERNS: Dict[str, List[str]] = {
    "ABNORMAL_ECG": [
        r"abnormal (ecg|ekg|electrocardiogram)",
        r"abnormal tracing",
    ],
    "AF": [
        r"atrial fibrillation",
        r"\bafib\b",
    ],
    "AFL": [
        r"atrial flutter",
    ],
    "AF_AFL_ATACHY": [
        r"atrial fibrillation (or|vs\.?|versus) (flutter|atrial tachycardia)",
        r"atrial flutter (or|vs\.?|versus) (fibrillation|atrial tachycardia)",
        r"atrial fibrillation[,/] flutter",
        r"atrial (fibrillation|flutter) vs",
    ],
    "AIVR": [
        r"accelerated idioventricular rhythm",
        r"\baivr\b",
    ],
    "ARTIFACT": [
        r"\bartifact\b",
        r"motion artifact",
        r"baseline artifact",
    ],
    "ATACHY": [
        r"ectopic atrial tachycardia",
        r"atrial tachycardia",
    ],
    "AV_2TO1": [
        r"av block,? 2:1",
        r"2:1 (a[- ]?v|av|atrioventricular) block",
        r"2 to 1 av block",
    ],
    "AVB1": [
        r"(1st|first)[- ]degree (a[- ]?v|av|atrioventricular) block",
        r"prolonged p[- ]?r interval",
        r"(a[- ]?v|av|atrioventricular) conduction delay",
    ],
    "AVB2": [
        r"(2nd|second)[- ]degree (a[- ]?v|av|atrioventricular) block",
        r"av block,? (mobitz|wenckebach|varying)",
        r"\bwenckebach\b",
        r"\bmobitz\b",
    ],
    "AVB3": [
        r"av block, complete",
        r"(complete|third[- ]degree|3rd[- ]degree) (a[- ]?v|av|atrioventricular) block",
        r"complete heart block",
    ],
    "AXIS_LEFT": [
        r"left(ward)? axis( deviation)?",
        r"\blad\b",
    ],
    "AXIS_RIGHT": [
        r"right(ward)? axis( deviation)?",
        r"\brad\b",
    ],
    "BORDERLINE_ECG": [
        r"borderline (ecg|ekg|electrocardiogram)",
        r"borderline tracing",
    ],
    "EAR": [
        r"ectopic atrial rhythm",
        r"ectopic atrial (bradycardia|pacemaker)",
    ],
    "EARLY_REPOL": [
        r"early repol(arization)?",
        r"normal early repol",
    ],
    "IRBBB": [
        r"incomplete right bundle[- ]?branch block",
        r"incomplete\s+rbbb",
        r"\birbbb\b",
    ],
    "ILBBB": [
        r"incomplete left bundle[- ]?branch block",
        r"incomplete\s+lbbb",
        r"\bilbbb\b",
    ],
    "IVCD": [
        r"idioventricular rhythm",
        r"nonspecific (intraventricular conduction delay|ivcd)",
        r"intraventricular conduction (delay|defect|disturbance)",
        r"\bi\.?v\.? conduction (delay|defect|disturbance)",
        r"ivcd, consider atypical",
        r"\bivcd\b",
    ],
    "JR": [
        r"junctional (rhythm|bradycardia|escape|tachycardia)",
        r"junctional escape",
    ],
    "LAFB": [
        r"left anterior fascicular block",
        r"\blafb\b",
    ],
    "LBBB": [
        r"(?<!incomplete )left bundle[- ]?branch block",
        r"(?<!incomplete )\blbbb\b",
    ],
    "LEAD_REVERSAL": [
        r"lead reversal",
        r"electrode reversal",
        r"lead placement error",
    ],
    "LPFB": [
        r"left posterior fascicular block",
        r"\blpfb\b",
    ],
    "LVH": [
        r"left ventricular hypertrophy",
        r"\blvh\b",
    ],
    "LQRSV": [
        r"low (qrs )?voltage",
        r"low amplitude",
        r"decreased voltage",
    ],
    "MI_ACUTE": [
        r"acute\b.{0,40}(myocardial infarction|mi\b|infarct)",
        r"\bstemi\b",
        r"evolving\b.{0,40}(myocardial infarction|mi\b|infarct)",
        r"acute st elevation",
    ],
    "MI_INDETERMINATE": [
        r"infarct.{0,40}(age (indeterminate|undetermined)|(indeterminate|undetermined) age)",
        r"(age (indeterminate|undetermined)|(indeterminate|undetermined) age).{0,40}infarct",
        r"myocardial infarction.{0,40}(indeterminate|undetermined)",
    ],
    "MI_OLD": [
        r"old\b.{0,40}(myocardial infarction|mi\b|infarct)",
        r"(myocardial infarction|infarct).{0,20}\bold\b",
        r"prior\b.{0,40}(myocardial infarction|mi\b|infarct)",
        r"previous\b.{0,40}(myocardial infarction|mi\b|infarct)",
    ],
    "NORMAL_ECG": [
        r"\bnormal (ecg|ekg|electrocardiogram)",
        r"\bnormal tracing",
        r"within normal limits",
    ],
    "NST_ABN": [
        r"nonspecific (st[- ]t|st segment[- ]t wave) (change|abnorm)",
        r"nonspecific repol(arization)? abnorm",
        r"repol abnrm",
        r"st[- ]t (wave )?changes",
        r"repolarization abnormality",
    ],
    "P_ABN": [
        r"p[- ]?wave abnormal",
        r"p[- ]?wave change",
        r"abnormal p[- ]?wave",
        r"bifid p[- ]?wave",
        r"biatrial enlargement",
        r"left atrial (enlargement|abnormality)",
        r"right atrial (enlargement|abnormality)",
    ],
    "PERICARDITIS": [
        r"pericarditis",
        r"pericardial (effusion|disease)",
    ],
    "PM": [
        r"paced rhythm",
        r"pacemaker rhythm",
        r"electronic pacemaker",
        r"biventricular pacing",
        r"a-v dual[- ]paced",
    ],
    "PM_A": [
        r"atrially paced",
        r"atrial pacemaker",
        r"atrial pacing",
    ],
    "PM_V": [
        r"ventricular[- ]paced",
        r"ventricular pacemaker",
        r"ventricular pacing",
    ],
    "POOR_QUALITY": [
        r"poor quality",
        r"poor signal",
        r"noisy (signal|tracing|ecg)",
        r"technically (poor|inadequate|suboptimal)",
    ],
    "PR_SHORT": [
        r"short p[- ]?r",
        r"p[- ]?r interval (is |)(short|shortened)",
    ],
    "PSVC": [
        r"premature (supraventricular|atrial|junctional) (complex|contraction|beat|impulse)",
        r"atrial premature (complex|contraction|beat|impulse|complexes)",
        r"supraventricular extrasystoles?",
        r"supraventricular (couplets?|triplets?)",
        r"aberrantly conducted supraventricular",
        r"\bp[asj]cs?\b",
        r"supraventricular bigeminy",
        r"supraventricular trigeminy",
    ],
    "PVC": [
        r"premature ventricular (complex|contraction|beat|impulse)",
        r"\bpvcs?\b",
        r"ventricular ectop",
        r"ventricular premature",
        r"(?<!supra)ventricular (couplets?|triplets?)",
        r"ventricular bigeminy",
        r"ventricular trigeminy",
    ],
    "QT_LONG": [
        r"(prolonged|long) qt(c)?",
        r"qtc (is |)(prolonged|elevated)",
        r"qt(c)? prolongation",
    ],
    "QT_SHORT": [
        r"short qt(c)?",
        r"qtc (is |)(short|shortened)",
    ],
    "RBBB": [
        r"(?<!incomplete )right bundle[- ]?branch block",
        r"(?<!incomplete )\brbbb\b",
    ],
    "PRWP": [
        r"(abnormal|poor|reversed) r[- ]?wave progression",
        r"poor r progression",
        r"early r[- ]?wave transition",
        r"early transition",
    ],
    "RVH": [
        r"right ventricular hypertrophy",
        r"\brvh\b",
    ],
    "SND": [
        r"sinus node dysfunction",
        r"sick sinus syndrome",
        r"sinoatrial block",
        r"\bsa block\b",
        r"sinus arrest",
        r"sinus pause",
    ],
    "SINUS_ARRHYTHM": [
        r"sinus arrhythmia",
    ],
    "SINUS_NORMAL": [
        r"normal sinus rhythm",
        r"sinus rhythm",
    ],
    "SINUS_BRADY": [
        r"sinus bradycardia",
    ],
    "SINUS_TACHY": [
        r"sinus tachycardia",
    ],
    "STD": [
        r"st (segment )?dep(ression|r\b)",
        r"st[- ]segment depression",
    ],
    "STE": [
        r"st (segment )?elevation",
        r"st[- ]segment elevation",
        r"st elev",
    ],
    "SVT": [
        r"supraventricular tachycardia",
        r"\bsvt\b",
    ],
    "T_ABN": [
        r"t[- ]wave (inversion|abnormal|change|flattening)",
        r"inverted t[ ,]",
        r"t wave inversions?",
        r"(nonspecific )?t (wave |)abnorm(al|alities|ality|)",
        r"abnormal t[, ]",
        r"st[- ]t (wave )?abnorm",
        r"abnrm t,? consider ischemia",
    ],
    "VT": [
        r"(?<!supra)ventricular tachycardia",
        r"\bvt\b",
    ],
    "WAPM": [
        r"wandering (atrial )?pacemaker",
    ],
    "WCT": [
        r"wide[- ]?qrs tachycardia",
        r"wide[- ]?complex tachycardia",
        r"tachycardia with wide[- ]?complex",
        r"\bwct\b",
    ],
    "WPW": [
        r"wolff[- ]?parkinson[- ]?white",
        r"\bwpw\b",
        r"delta wave",
        r"pre[- ]?excitation",
        r"accessory pathway",
        r"ventricular pre[- ]?excitation",
    ],
}

_COMPILED: Dict[str, re.Pattern] = {
    label: re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
    for label, patterns in MIMIC_LABEL_PATTERNS.items()
}
_REPORT_COLS: List[str] = [f"report_{i}" for i in range(18)]


# MIMIC-IV hosp module tables and the date column to use from each.
# Ordered roughly by table size so smaller tables are read first.
# patients.dod is intentionally omitted — death is tracked separately;
# last_followup_dt should reflect the last clinical appearance.
_FOLLOWUP_SOURCES = [
    ("admissions.csv.gz", "admittime"),
    ("admissions.csv.gz", "dischtime"),
    ("hcpcsevents.csv.gz", "chartdate"),
    ("omr.csv.gz", "chartdate"),
    ("poe.csv.gz", "ordertime"),
    ("prescriptions.csv.gz", "stoptime"),
    ("pharmacy.csv.gz", "stoptime"),
    ("microbiologyevents.csv.gz", "charttime"),
    ("emar.csv.gz", "charttime"),
    ("labevents.csv.gz", "charttime"),
    ("patients.csv.gz", "dod"),
]


def parse_mimic_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Parse MIMIC-IV-ECG machine measurement statements into binary labels.

    Scans report_0 … report_17 columns (GE MUSE cardiologist overread
    statements) and returns one binary float column per abnormality in
    MIMIC_ABNORMALITY_NAME_MAP.

    Parameters
    ----------
    df : pd.DataFrame
        machine_measurements.csv, indexed by study_id.

    Returns
    -------
    pd.DataFrame
        Binary float columns for each label in MIMIC_ABNORMALITY_NAME_MAP, with the same index as df.
    """
    report_cols = [c for c in _REPORT_COLS if c in df.columns]
    text = (
        df[report_cols]
        .fillna("")
        .apply(lambda row: " | ".join(s for s in row if s), axis=1)
        .str.lower()
    )

    labels = {
        label: np.array(
            [float(bool(pattern.search(t))) for t in text], dtype=np.float32
        )
        for label, pattern in _COMPILED.items()
    }
    return pd.DataFrame(labels, index=df.index)


def _last_event_per_subject(
    filepath: Path, date_col: str, batch_size: int = 10000
) -> Optional[pd.Series]:
    """Return a Series (indexed by subject_id) of the max date in date_col.

    Reads in chunks to handle large tables (e.g. labevents). Returns None
    when the file doesn't exist or the date column is absent.
    """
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
    return pd.concat(per_chunk).groupby("subject_id").max().rename(date_col)


def get_mimic_last_followup(
    hosp_dir: Path,
    edstays_path: Optional[Path] = None,
    ecg_record_list_path: Optional[Path] = None,
    batch_size: int = 10000,
) -> pd.DataFrame:
    """Build a per-subject last follow-up date table from MIMIC-IV clinical tables.

    Scans inpatient and outpatient event tables, computes the most recent event
    date per subject_id, and returns a two-column DataFrame ready to merge into
    a cohort table. Date of death is intentionally excluded so that
    last_followup_dt reflects the last time the patient appeared in the clinical
    record rather than when they died.

    Parameters
    ----------
    hosp_dir : Path
        Directory containing MIMIC-IV hosp module files
        (admissions.csv.gz, labevents.csv.gz, etc.).
    edstays_path : Path, optional
        Path to MIMIC-IV-ED edstays.csv.gz. When provided, ED visit times are
        included as follow-up events.
    ecg_record_list_path : Path, optional
        Path to MIMIC-IV-ECG record_list.csv. When provided, ECG acquisition
        times are included as follow-up events.
    batch_size : int
        Chunk size used when reading large tables (default 10 000).

    Returns
    -------
    pd.DataFrame
        Columns: subject_id (int), last_followup_dt (datetime64[ns]).
        One row per subject; subjects with no recoverable dates are omitted.
    """
    hosp_dir = Path(hosp_dir)
    series_list = []

    for filename, date_col in _FOLLOWUP_SOURCES:
        s = _last_event_per_subject(hosp_dir / filename, date_col, batch_size)
        if s is not None:
            logger.info("  loaded %s[%s]: %d subjects", filename, date_col, len(s))
            series_list.append(s)

    if edstays_path is not None:
        for date_col in ("intime", "outtime"):
            s = _last_event_per_subject(Path(edstays_path), date_col, batch_size)
            if s is not None:
                logger.info("  loaded edstays[%s]: %d subjects", date_col, len(s))
                series_list.append(s)

    if ecg_record_list_path is not None:
        s = _last_event_per_subject(Path(ecg_record_list_path), "ecg_time", batch_size)
        if s is not None:
            logger.info("  loaded record_list[ecg_time]: %d subjects", len(s))
            series_list.append(s)

    if not series_list:
        logger.warning("No follow-up sources found under %s", hosp_dir)
        return pd.DataFrame(columns=["subject_id", "last_followup_dt"])

    df = pd.concat(series_list, axis=1)
    df = df.apply(pd.to_datetime, errors="coerce")
    last_followup = df.max(axis=1, skipna=True).rename("last_followup_dt")
    out = last_followup.reset_index().rename(columns={"subject_id": "subject_id"})
    out = out.dropna(subset=["last_followup_dt"]).reset_index(drop=True)
    logger.info("get_mimic_last_followup: %d subjects with a follow-up date", len(out))
    return out
