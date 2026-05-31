import argparse
import logging
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_PTBXL_BASE = "https://physionet.org/files/ptb-xl/1.0.3"
_CODE15_ZENODO_API = "https://zenodo.org/api/records/4916206/files"
_CODE15_N_PARTS = 18
_CODE15_RECORDS_PER_PART = 20000
_MIMIC_BASE = "https://physionet.org/files/mimic-iv-ecg/1.0"
_MIMICIV_CLINICAL_BASE = "https://physionet.org/files/mimiciv/3.1"
_MIMICIV_ED_BASE = "https://physionet.org/files/mimic-iv-ed/2.2/ed"
_MIMICIV_HOSP_FILES = [
    "admissions.csv.gz",
    "patients.csv.gz",
    "diagnoses_icd.csv.gz",
    "d_icd_diagnoses.csv.gz",
    "procedures_icd.csv.gz",
    "d_icd_procedures.csv.gz",
    "hcpcsevents.csv.gz",
    "labevents.csv.gz",
    "microbiologyevents.csv.gz",
    "pharmacy.csv.gz",
    "poe.csv.gz",
    "prescriptions.csv.gz",
    "transfers.csv.gz",
]


def _download_file(url: str, dest: Path, auth=None, retries: int = 5) -> None:
    """Download url to dest, skipping if already present.

    Uses wget for authenticated downloads (PhysioNet rejects preemptive Basic
    Auth from requests), and requests for public URLs.
    """
    import requests

    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            if auth:
                subprocess.run(
                    ["wget", "-q", "--show-progress",
                     f"--user={auth[0]}", f"--password={auth[1]}",
                     "-O", str(tmp), url],
                    check=True,
                )
            else:
                resp = requests.get(url, stream=True, timeout=60)
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.rename(dest)
            return
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise
            wait = 2 ** attempt
            logger.warning("Attempt %d/%d failed for %s (%s). Retrying in %ds...",
                           attempt, retries, dest.name, exc, wait)
            time.sleep(wait)


def download_ptbxl(dest_dir: Path, n_records: int | None = None) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / "ptbxl_database.csv"
    _download_file(f"{_PTBXL_BASE}/ptbxl_database.csv", csv_path)

    df = pd.read_csv(csv_path)
    if n_records is not None:
        df = df.head(n_records)

    records = [
        (dest_dir / (rec + ext), f"{_PTBXL_BASE}/{rec}{ext}")
        for rec in df["filename_hr"]
        for ext in (".hea", ".dat")
    ]
    for dest, url in tqdm(records, desc="PTB-XL"):
        _download_file(url, dest)
    logger.info("PTB-XL download complete: %s", dest_dir)


def download_code15(dest_dir: Path, n_records: int | None = None) -> None:
    import math

    dest_dir.mkdir(parents=True, exist_ok=True)
    _download_file(f"{_CODE15_ZENODO_API}/exams.csv/content", dest_dir / "exams.csv")

    if any(p.is_dir() for p in dest_dir.iterdir()):
        logger.info("CODE-15%%: preprocessed directory found, skipping HDF5 download.")
        return

    n_parts = math.ceil(n_records / _CODE15_RECORDS_PER_PART) if n_records else _CODE15_N_PARTS
    for i in tqdm(range(n_parts), desc="CODE-15%"):
        hdf5_path = dest_dir / f"exams_part{i}.hdf5"
        if hdf5_path.exists():
            continue
        zip_path = dest_dir / f"exams_part{i}.zip"
        _download_file(f"{_CODE15_ZENODO_API}/exams_part{i}.zip/content", zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
        zip_path.unlink()
    logger.info("CODE-15%% download complete: %s", dest_dir)


_MIMIC_META_FILES = [
    "record_list.csv",
    "machine_measurements.csv",
    "machine_measurements_data_dictionary.csv",
    "waveform_note_links.csv",
]


def download_mimic(
    dest_dir: Path,
    auth: tuple[str, str],
    n_records: int | None = None,
    workers: int = 1,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)

    for fname in _MIMIC_META_FILES:
        _download_file(f"{_MIMIC_BASE}/{fname}", dest_dir / fname, auth=auth)

    df = pd.read_csv(dest_dir / "record_list.csv", low_memory=False)
    if n_records is not None:
        df = df.head(n_records)

    records = [
        (dest_dir / (rec + ext), f"{_MIMIC_BASE}/{rec}{ext}")
        for rec in df["path"]
        for ext in (".hea", ".dat")
    ]

    failed = 0
    if workers <= 1:
        for dest, url in tqdm(records, desc="MIMIC-IV-ECG waveforms"):
            try:
                _download_file(url, dest, auth=auth)
            except Exception as exc:
                logger.warning("Failed %s: %s", dest.name, exc)
                failed += 1
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_download_file, url, dest, auth): dest for dest, url in records}
            with tqdm(total=len(futures), desc="MIMIC-IV-ECG waveforms") as bar:
                for fut in as_completed(futures):
                    bar.update(1)
                    try:
                        fut.result()
                    except Exception as exc:
                        logger.warning("Failed %s: %s", futures[fut].name, exc)
                        failed += 1

    if failed:
        logger.warning("MIMIC-IV-ECG: %d files failed", failed)
    logger.info("MIMIC-IV-ECG download complete: %s", dest_dir)


def download_mimic_clinical(dest_dir: Path, auth: tuple[str, str]) -> None:
    hosp_dir = dest_dir / "hosp"
    hosp_dir.mkdir(parents=True, exist_ok=True)
    for fname in tqdm(_MIMICIV_HOSP_FILES, desc="MIMIC-IV clinical"):
        _download_file(f"{_MIMICIV_CLINICAL_BASE}/hosp/{fname}", hosp_dir / fname, auth=auth)
    logger.info("MIMIC-IV clinical download complete: %s", dest_dir)


def download_mimic_ed(dest_dir: Path, auth: tuple[str, str]) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    _download_file(f"{_MIMICIV_ED_BASE}/edstays.csv.gz", dest_dir / "edstays.csv.gz", auth=auth)
    logger.info("MIMIC-IV-ED download complete: %s", dest_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download ECG pretraining datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain"),
                   help="Root directory where datasets will be saved.")
    p.add_argument("--datasets", nargs="+",
                   choices=["ptbxl", "code15", "mimic", "mimic_clinical", "mimic_ed"],
                   default=["ptbxl", "code15", "mimic"],
                   help="Which datasets to download.")
    p.add_argument("--n-records", type=int, default=None, metavar="N",
                   help="Download only the first N records (for testing).")
    p.add_argument("--physionet-user", default=os.environ.get("PHYSIONET_USER"),
                   help="PhysioNet username. Also read from $PHYSIONET_USER.")
    p.add_argument("--physionet-password", default=os.environ.get("PHYSIONET_PASSWORD"),
                   help="PhysioNet password. Also read from $PHYSIONET_PASSWORD.")
    p.add_argument("--workers", type=int, default=1, metavar="N",
                   help="Number of parallel download workers for MIMIC-IV-ECG waveforms.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if "ptbxl" in args.datasets:
        download_ptbxl(args.data_dir / "PTB-XL", n_records=args.n_records)

    if "code15" in args.datasets:
        download_code15(args.data_dir / "CODE15", n_records=args.n_records)

    if any(d in args.datasets for d in ("mimic", "mimic_clinical", "mimic_ed")):
        if not args.physionet_user or not args.physionet_password:
            logger.error("MIMIC datasets require PhysioNet credentials. "
                         "Pass --physionet-user / --physionet-password or set "
                         "PHYSIONET_USER / PHYSIONET_PASSWORD.")
            sys.exit(1)
        auth = (args.physionet_user, args.physionet_password)
        if "mimic" in args.datasets:
            download_mimic(args.data_dir / "MIMIC-IV-ECG", auth=auth, n_records=args.n_records, workers=args.workers)
        if "mimic_clinical" in args.datasets:
            download_mimic_clinical(args.data_dir / "MIMIC-IV", auth=auth)
        if "mimic_ed" in args.datasets:
            download_mimic_ed(args.data_dir / "MIMIC-IV-ED", auth=auth)


if __name__ == "__main__":
    main()
