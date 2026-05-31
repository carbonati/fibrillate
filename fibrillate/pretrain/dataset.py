from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _pad_or_crop(x: np.ndarray, length: int) -> np.ndarray:
    """Ensure the temporal axis has exactly length samples.

    Centre-crops when too long; symmetrically zero-pads when too short.

    Parameters
    ----------
    x : np.ndarray
        Shape (num_leads, T).
    length : int
        Target number of time samples.

    Returns
    -------
    np.ndarray
        Shape (num_leads, length).
    """
    T = x.shape[-1]
    if T == length:
        return x
    if T > length:
        start = (T - length) // 2
        return x[:, start : start + length]
    pad = length - T
    left = pad // 2
    right = pad - left
    return np.pad(x, ((0, 0), (left, right)), mode="constant")


class PretrainDataset(Dataset):
    """Multi-task pretraining dataset for FIBRILLATE.

    Parameters
    ----------
    df_cohort : pd.DataFrame
        Must have study_id and path columns.
        Task label columns are optional (NaN-padded when absent).
    task_columns : list of str
        Flat ordered list of label columns to return, matching the order
        expected by the Trainer (all tasks concatenated).
    temporal_dim : int
        Number of temporal samples per ECG (default 5000).
    mv_per_unit : float
        Scaling factor from raw units to millivolts (default 1.0).
    augmentor : callable, optional
        Augmentation callable applied to each ECG array.
    dtype : str
        NumPy dtype for returned ECG tensors (default "float32").
    """

    def __init__(
        self,
        df_cohort: pd.DataFrame,
        task_columns: List[str],
        temporal_dim: int = 5000,
        mv_per_unit: float = 1.0,
        augmentor=None,
        dtype: str = "float32",
    ):
        self.task_columns = task_columns
        self.temporal_dim = temporal_dim
        self.mv_per_unit = mv_per_unit
        self.augmentor = augmentor
        self.dtype = dtype

        self._study_ids: List[str] = []
        self._paths: Dict[str, Path] = {}
        self._labels: Dict[str, np.ndarray] = {}

        self._prepare(df_cohort)

    def _prepare(self, df: pd.DataFrame) -> None:
        """Index valid rows from the cohort DataFrame.

        Rows whose data.npy file does not exist on disk are silently
        skipped.  Missing label columns are filled with NaN.

        Parameters
        ----------
        df : pd.DataFrame
        """
        for row in df.itertuples(index=False):
            path = Path(row.path) / "data.npy"
            if not path.exists():
                continue
            sid = str(row.study_id)
            self._study_ids.append(sid)
            self._paths[sid] = Path(row.path)

            label_vec = []
            for col in self.task_columns:
                val = getattr(row, col, float("nan"))
                label_vec.append(float(val) if val is not None else float("nan"))
            self._labels[sid] = np.array(label_vec, dtype="float32")

    def __len__(self) -> int:
        return len(self._study_ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load and return a single (ECG, labels) pair.

        Parameters
        ----------
        index : int

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            ECG tensor of shape (num_leads, temporal_dim) and a label
            vector of shape (len(task_columns),) with NaN for missing
            labels.
        """
        sid = self._study_ids[index]
        x = np.load(self._paths[sid] / "data.npy").astype("float32") * self.mv_per_unit
        x = _pad_or_crop(x, self.temporal_dim)
        if self.augmentor is not None:
            x = self.augmentor(x)
        return (
            torch.from_numpy(x.astype(self.dtype)),
            torch.from_numpy(self._labels[sid]),
        )

    def reset_state(self, seed: Optional[int] = None) -> None:
        """Re-seed the augmentor's random state.

        Call between epochs or before spawning DataLoader workers to avoid
        all workers producing identical augmentation sequences.

        Parameters
        ----------
        seed : int or None
        """
        if self.augmentor is not None and hasattr(self.augmentor, "reset_state"):
            self.augmentor.reset_state(seed)

    @property
    def study_ids(self) -> List[str]:
        """Ordered list of study identifiers in dataset order."""
        return list(self._study_ids)
