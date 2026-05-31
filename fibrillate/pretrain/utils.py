import datetime

import numpy as np
import pandas as pd


def compute_age(event_dt: pd.Timestamp, anchor_year: int, anchor_age: int) -> int:
    """Return patient age at the time of an event.

    Parameters
    ----------
    event_dt : pd.Timestamp
        Timestamp of the event (e.g. ECG acquisition time).
    anchor_year : int
        MIMIC-IV deidentified anchor year (2100–2200).
    anchor_age : int
        Patient age at anchor_year.

    Returns
    -------
    int
    """
    anchor_dt = datetime.datetime(int(anchor_year), 1, 1)
    years_since_anchor = (event_dt - anchor_dt).days // 365
    return anchor_age + years_since_anchor


def compute_days_to_event(
    event_dt: pd.Timestamp, target_dt: pd.Timestamp
) -> float | None:
    """Return decimal days from event_dt to target_dt.

    Parameters
    ----------
    event_dt : pd.Timestamp
    target_dt : pd.Timestamp

    Returns
    -------
    float or None
        None when either timestamp is missing.
    """
    if pd.isna(event_dt) or pd.isna(target_dt):
        return None
    delta = target_dt - event_dt
    return delta.days + delta.seconds / 86400


def get_anchor_event_dt(
    event_dt: pd.Timestamp,
    anchor_year: int,
    anchor_year_group: str,
) -> datetime.datetime:
    """Estimate the real-world datetime of an event from MIMIC-IV deidentified timestamps.

    MIMIC-IV shifts all dates by a per-patient offset so that anchor_year
    falls somewhere in 2100–2200.  This function reverses that shift using the
    anchor_year_group (e.g. "2008 - 2010") to recover an approximate
    calendar datetime.

    Parameters
    ----------
    event_dt : pd.Timestamp
        Deidentified event timestamp.
    anchor_year : int
        MIMIC-IV deidentified anchor year.
    anchor_year_group : str
        String range such as "2008 - 2010"; its midpoint is used as the
        real-world anchor year.

    Returns
    -------
    datetime.datetime
    """
    event_dt = pd.Timestamp(event_dt)
    time_since_anchor = event_dt - datetime.datetime(anchor_year, 1, 1)
    real_anchor_year = int(np.mean([int(y) for y in anchor_year_group.split("-")]))
    return datetime.datetime(real_anchor_year, 1, 1) + time_since_anchor
