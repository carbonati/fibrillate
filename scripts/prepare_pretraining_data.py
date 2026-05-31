import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from fibrillate.preprocessing.ecg import (
    iter_ecg_code15,
    preprocess_and_save_ecg_code15,
    preprocess_and_save_ecg_mimic,
    preprocess_and_save_ecg_ptbxl,
)
from fibrillate.pretrain.encounters import get_mimic_encounters
from fibrillate.pretrain.labels import parse_code15_labels, parse_ptbxl_labels
from fibrillate.pretrain.mimic import parse_mimic_labels
from fibrillate.pretrain.utils import compute_age, compute_days_to_event

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def prepare_ptbxl(
    working_dir: Path,
    output_dir: Path,
    n_records: int | None = None,
    overwrite: bool = False,
) -> None:
    waveforms_dir = output_dir / "PTB-XL" / "waveforms"

    meta_path = working_dir / "ptbxl_database.csv"
    if not meta_path.exists():
        logger.error("PTB-XL metadata not found: %s", meta_path)
        sys.exit(1)

    df_meta = pd.read_csv(meta_path, index_col="ecg_id")
    if n_records is not None:
        df_meta = df_meta.head(n_records)

    df_labels = parse_ptbxl_labels(df_meta)

    data, failed = [], 0
    for ecg_id, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="PTB-XL"):
        study_id = str(int(ecg_id))
        study_dir = waveforms_dir / study_id

        if overwrite or not (study_dir / "data.npy").exists():
            try:
                preprocess_and_save_ecg_ptbxl(
                    working_dir / row["filename_hr"],
                    waveforms_dir,
                    metadata_row={"ecg_id": ecg_id, **row.to_dict()},
                )
            except Exception as exc:
                logger.warning("PTB-XL ecg_id=%s failed: %s", ecg_id, exc)
                failed += 1
                continue

        data.append(
            {
                "study_id": study_id,
                "path": str(study_dir),
                "patient_id": row.get("patient_id"),
                "age": row.get("age"),
                "sex": row.get("sex"),
                "pacemaker": row.get("pacemaker"),
                **df_labels.loc[ecg_id].to_dict(),
            }
        )

    if failed:
        logger.warning("PTB-XL: %d records failed", failed)

    cohort_path = output_dir / "PTB-XL" / "cohort.csv"
    pd.DataFrame(data).to_csv(cohort_path, index=False)
    logger.info("PTB-XL: cohort saved → %s (%d records)", cohort_path, len(data))


def prepare_code15(
    working_dir: Path,
    output_dir: Path,
    n_records: int | None = None,
    overwrite: bool = False,
) -> None:
    waveforms_dir = output_dir / "CODE15" / "waveforms"

    hdf5_files = sorted(working_dir.glob("exams_part*.hdf5"))
    if not hdf5_files:
        logger.error("No CODE-15%% HDF5 files found in %s", working_dir)
        sys.exit(1)

    df_exams = None
    df_labels = None
    exams_csv = working_dir / "exams.csv"
    if exams_csv.exists():
        df_exams = pd.read_csv(exams_csv).set_index("exam_id")
        df_labels = parse_code15_labels(df_exams)

    data, failed, n_processed = [], 0, 0
    for hdf5_path in hdf5_files:
        for exam_id, x, fs in iter_ecg_code15(hdf5_path):
            if n_records is not None and n_processed >= n_records:
                break

            study_id = str(exam_id)
            study_dir = waveforms_dir / study_id
            meta = (
                df_exams.loc[exam_id].to_dict()
                if (df_exams is not None and exam_id in df_exams.index)
                else {}
            )

            if overwrite or not (study_dir / "data.npy").exists():
                try:
                    preprocess_and_save_ecg_code15(
                        x, fs, exam_id, waveforms_dir, metadata_row=meta
                    )
                except Exception as exc:
                    logger.warning("CODE-15%% exam_id=%s failed: %s", exam_id, exc)
                    failed += 1
                    continue

            is_male = meta.get("is_male")
            labels = (
                df_labels.loc[exam_id].to_dict()
                if (df_labels is not None and exam_id in df_labels.index)
                else {}
            )
            data.append(
                {
                    "study_id": study_id,
                    "path": str(study_dir),
                    "patient_id": meta.get("patient_id"),
                    "age": meta.get("age"),
                    "is_male": None if pd.isna(is_male) else int(bool(is_male)),
                    **labels,
                }
            )
            n_processed += 1

        if n_records is not None and n_processed >= n_records:
            break

    if failed:
        logger.warning("CODE-15%%: %d records failed", failed)

    cohort_path = output_dir / "CODE15" / "cohort.csv"
    pd.DataFrame(data).to_csv(cohort_path, index=False)
    logger.info("CODE-15%%: cohort saved → %s (%d records)", cohort_path, len(data))


def prepare_mimic(
    working_dir: Path,
    output_dir: Path,
    patients_path: Path,
    hosp_dir: Path | None = None,
    edstays_path: Path | None = None,
    n_records: int | None = None,
    overwrite: bool = False,
) -> None:
    waveforms_dir = output_dir / "MIMIC-IV-ECG" / "waveforms"

    record_list_path = working_dir / "record_list.csv"
    if not record_list_path.exists():
        logger.error("MIMIC-IV-ECG record list not found: %s", record_list_path)
        sys.exit(1)

    df_records = pd.read_csv(record_list_path, low_memory=False)
    if n_records is not None:
        df_records = df_records.head(n_records)

    # merge patient demographics to compute age and days_to_mortality
    if patients_path.exists():
        df_patients = pd.read_csv(
            patients_path,
            usecols=["subject_id", "anchor_age", "anchor_year", "dod"],
            compression="gzip",
        )
        df_records = df_records.merge(df_patients, on="subject_id", how="left")
        ecg_dt = pd.to_datetime(df_records["ecg_time"])
        dod_dt = pd.to_datetime(df_records["dod"])
        df_records["age"] = [
            compute_age(t, yr, aa) if pd.notna(t) and pd.notna(yr) else None
            for t, yr, aa in zip(
                ecg_dt, df_records["anchor_year"], df_records["anchor_age"]
            )
        ]
        df_records["days_to_mortality"] = [
            compute_days_to_event(t, d) for t, d in zip(ecg_dt, dod_dt)
        ]
        logger.info(
            "MIMIC-IV-ECG: patient demographics merged for %d records", len(df_records)
        )
    else:
        logger.warning("MIMIC-IV patients not found: %s", patients_path)

    # build the per-subject encounter table
    followup_path = output_dir / "MIMIC-IV-ECG" / "subject_followup.csv"
    df_followup = None
    if hosp_dir is not None and hosp_dir.exists():
        df_followup = get_mimic_encounters(
            hosp_dir,
            edstays_path=edstays_path,
            ecg_record_list_path=record_list_path,
        )
        followup_path.parent.mkdir(parents=True, exist_ok=True)
        df_followup.to_csv(followup_path, index=False)
        logger.info(
            "MIMIC-IV-ECG: follow-up table saved → %s (%d subjects)",
            followup_path,
            len(df_followup),
        )
    else:
        logger.warning(
            "MIMIC-IV-ECG: no hosp_dir provided and no cached follow-up table found; "
            "days_to_last_follow_up will be omitted"
        )

    if df_followup is not None:
        df_records = df_records.merge(df_followup, on="subject_id", how="left")
        ecg_dt = pd.to_datetime(df_records["ecg_time"])
        df_records["days_to_last_follow_up"] = (
            df_records["last_encounter_dt"] - ecg_dt
        ).dt.days

    df_labels = None
    measurements_path = working_dir / "machine_measurements.csv"
    if measurements_path.exists():
        df_machine = pd.read_csv(measurements_path, low_memory=False)
        if "study_id" in df_machine.columns:
            df_machine = df_machine.set_index("study_id")
            df_machine.index = df_machine.index.astype(str)
            df_labels = parse_mimic_labels(df_machine)
            logger.info("MIMIC-IV-ECG: labels parsed for %d studies", len(df_labels))

    data, failed = [], 0
    for _, row in tqdm(
        df_records.iterrows(), total=len(df_records), desc="MIMIC-IV-ECG"
    ):
        rec_path = row["path"]
        study_id = str(row.get("study_id", Path(rec_path).parent.name))
        study_dir = waveforms_dir / study_id

        if overwrite or not (study_dir / "data.npy").exists():
            try:
                preprocess_and_save_ecg_mimic(
                    working_dir / rec_path, waveforms_dir, metadata_row=row.to_dict()
                )
            except Exception as exc:
                logger.warning("MIMIC-IV-ECG study=%s failed: %s", study_id, exc)
                failed += 1
                continue

        labels = (
            df_labels.loc[study_id].to_dict()
            if (df_labels is not None and study_id in df_labels.index)
            else {}
        )
        age = row.get("age")
        days_to_mortality = row.get("days_to_mortality")
        days_to_last_follow_up = row.get("days_to_last_follow_up")
        data.append(
            {
                "study_id": study_id,
                "path": str(study_dir),
                "patient_id": row.get("subject_id"),
                "age": None if pd.isna(age) else int(age),
                "days_to_mortality": (
                    None if pd.isna(days_to_mortality) else days_to_mortality
                ),
                "days_to_last_follow_up": (
                    None if pd.isna(days_to_last_follow_up) else days_to_last_follow_up
                ),
                **labels,
            }
        )

    if failed:
        logger.warning("MIMIC-IV-ECG: %d records failed", failed)

    cohort_path = output_dir / "MIMIC-IV-ECG" / "cohort.csv"
    pd.DataFrame(data).to_csv(cohort_path, index=False)
    logger.info("MIMIC-IV-ECG: cohort saved → %s (%d records)", cohort_path, len(data))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preprocess ECG pretraining data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        choices=["ptbxl", "code15", "mimic"],
        default=["ptbxl", "code15", "mimic"],
        help="Datasets to preprocess.",
    )
    p.add_argument(
        "--working-dir",
        type=Path,
        default=Path("data/pretraining"),
        dest="working_dir",
        help="Root directory containing raw downloaded datasets.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/preprocessed"),
        dest="output_dir",
        help="Root output directory for preprocessed ECGs and cohort CSVs.",
    )
    p.add_argument(
        "--n-records",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N records per dataset (for testing).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-process ECGs even if data.npy already exists.",
    )
    p.add_argument(
        "--mimic-hosp-dir",
        type=Path,
        default=None,
        dest="mimic_hosp_dir",
        help="Path to MIMIC-IV hosp module directory (admissions.csv.gz etc.). "
        "Used to build the per-subject last follow-up date table. "
        "Defaults to <working-dir>/MIMIC-IV/hosp.",
    )
    p.add_argument(
        "--mimic-ed-dir",
        type=Path,
        default=None,
        dest="mimic_ed_dir",
        help="Path to MIMIC-IV-ED directory containing edstays.csv.gz. "
        "When provided, ED visit times are included in last follow-up.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if "ptbxl" in args.datasets:
        prepare_ptbxl(
            args.working_dir / "PTB-XL", args.output_dir, args.n_records, args.overwrite
        )

    if "code15" in args.datasets:
        prepare_code15(
            args.working_dir / "CODE15", args.output_dir, args.n_records, args.overwrite
        )

    if "mimic" in args.datasets:
        hosp_dir = args.mimic_hosp_dir or (args.working_dir / "MIMIC-IV" / "hosp")
        edstays_path = (
            args.mimic_ed_dir / "edstays.csv.gz"
            if args.mimic_ed_dir
            else args.working_dir / "MIMIC-IV-ED" / "edstays.csv.gz"
        )
        prepare_mimic(
            args.working_dir / "MIMIC-IV-ECG",
            args.output_dir,
            patients_path=hosp_dir / "patients.csv.gz",
            hosp_dir=hosp_dir,
            edstays_path=edstays_path,
            n_records=args.n_records,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
