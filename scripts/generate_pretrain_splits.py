import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fibrillate.pretrain.labels import get_all_target_names, prepare_cohort

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_DATASET_DIRS = {
    "MIMIC-IV-ECG": "MIMIC-IV-ECG",
    "PTB-XL": "PTB-XL",
    "CODE15": "CODE15",
}


def assign_splits(
    patient_ids: pd.Series,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> pd.Series:
    """Map each patient_id to 'train', 'val', or 'test'."""
    rng = np.random.default_rng(seed)
    unique = patient_ids.dropna().unique()
    rng.shuffle(unique)
    n = len(unique)
    n_test = int(n * test_frac)
    n_val  = int(n * val_frac)
    split_map = (
        {pid: "test"  for pid in unique[:n_test]}
        | {pid: "val"  for pid in unique[n_test: n_test + n_val]}
        | {pid: "train" for pid in unique[n_test + n_val:]}
    )
    return patient_ids.map(split_map).fillna("train")


def load_dataset(cohort_path: Path, dataset_name: str) -> pd.DataFrame:
    df = pd.read_csv(cohort_path, low_memory=False)
    df = prepare_cohort(df)
    df["dataset"] = dataset_name
    df["study_id"] = df["study_id"].astype(str)
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Build combined pretraining cohort with splits.")
    p.add_argument("--preprocessed-dir", type=Path, default=Path("data/preprocessed"),
                   help="Root directory of preprocessed dataset folders.")
    p.add_argument("--output-dir", type=Path, default=Path("data/preprocessed"),
                   help="Where to write pretrain_cohort.csv.")
    p.add_argument("--val-frac",  type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    dfs = []
    for dataset_name, subdir in _DATASET_DIRS.items():
        cohort_path = args.preprocessed_dir / subdir / "cohort.csv"
        if not cohort_path.exists():
            logger.warning("Cohort not found, skipping: %s", cohort_path)
            continue
        df = load_dataset(cohort_path, dataset_name)
        logger.info("Loaded %s: %d records", dataset_name, len(df))
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)

    # unique identifier across datasets
    df_all["pretrain_id"] = df_all["dataset"] + "_" + df_all["study_id"]

    # patient-level split — fall back to study_id when patient_id is missing
    split_key = df_all["patient_id"].fillna(df_all["pretrain_id"])
    df_all["split"] = assign_splits(split_key, args.val_frac, args.test_frac, args.seed)

    counts = df_all["split"].value_counts().to_dict()
    logger.info("Split counts: %s", counts)
    logger.info("Dataset counts:\n%s", df_all.groupby(["dataset", "split"]).size().to_string())

    keep_cols = ["pretrain_id", "study_id", "dataset", "path", "patient_id", "split"]
    keep_cols += get_all_target_names()
    keep_cols = [c for c in keep_cols if c in df_all.columns]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "pretrain_cohort.csv"
    df_all[keep_cols].to_csv(out_path, index=False)
    logger.info("Saved pretrain cohort → %s (%d records)", out_path, len(df_all))


if __name__ == "__main__":
    main()
