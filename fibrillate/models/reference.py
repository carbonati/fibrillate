from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import cross_val_score


class ReferenceModel:
    """Random Forest VF predictor trained on pre-extracted ECG features.

    Parameters
    ----------
    n_estimators : int
        Number of trees (default 1000).
    max_depth : int or None
        Maximum tree depth.  None grows trees until pure leaves.
        Can be tuned automatically with :meth:`cv_tune_depth`.
    random_state : int
        Random seed for reproducibility.
    n_jobs : int
        Number of parallel jobs for training and inference (default -1 = all
        available cores).
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        max_depth: Optional[int] = None,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs
        self._clf: Optional[RandomForestClassifier] = None
        self._feature_cols: Optional[List[str]] = None

    def _build_clf(self) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            criterion="gini",
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )

    def _to_array(
        self,
        df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Extract the feature matrix from df.

        Parameters
        ----------
        df : pd.DataFrame
            Feature table with one row per recording.
        feature_cols : list of str, optional
            Columns to use.  Falls back to self._feature_cols (set during
            :meth:`fit`).

        Returns
        -------
        np.ndarray
            Shape (N, num_features), dtype float32.

        Raises
        ------
        ValueError
            If no feature columns are known (call :meth:`fit` first or pass
            feature_cols explicitly) or if any column is missing from df.
        """
        cols = feature_cols or self._feature_cols
        if cols is None:
            raise ValueError(
                "feature_cols is not set. Pass feature_cols explicitly or call fit() first."
            )
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns missing from DataFrame: {missing}")
        return df[cols].to_numpy(dtype=np.float32)

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "label",
        feature_cols: Optional[List[str]] = None,
    ) -> "ReferenceModel":
        """Fit the Random Forest on a pre-extracted feature DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Feature table with one row per recording.  Must contain
            target_col and all columns in feature_cols.
        target_col : str
            Column with binary labels (0/1, default "label").
        feature_cols : list of str, optional
            Feature columns to use.  Required on the first call; subsequent
            calls (e.g. across folds) reuse self._feature_cols when omitted.

        Returns
        -------
        ReferenceModel
            self for chaining.
        """
        if feature_cols is not None:
            self._feature_cols = feature_cols

        X = self._to_array(df)
        y = df[target_col].to_numpy(dtype=int)

        self._clf = self._build_clf()
        self._clf.fit(X, y)
        return self

    def cv_tune_depth(
        self,
        df: pd.DataFrame,
        target_col: str = "label",
        feature_cols: Optional[List[str]] = None,
        candidate_depths: Optional[List[Optional[int]]] = None,
        cv: int = 5,
    ) -> Optional[int]:
        """Select max_depth via cross-validated AUROC.

        Searches candidate_depths using a 100-tree forest for speed,
        then sets self.max_depth to the best value.

        Parameters
        ----------
        df : pd.DataFrame
            Feature table (same format as :meth:`fit`).
        target_col : str
            Binary label column (default "label").
        feature_cols : list of str, optional
            Feature columns.  Falls back to self._feature_cols.
        candidate_depths : list of int or None, optional
            Depths to evaluate.  Defaults to [None, 5, 10, 15, 20].
        cv : int
            Number of cross-validation folds (default 5).

        Returns
        -------
        int or None
            Best depth; also stored as self.max_depth.
        """
        X = self._to_array(df, feature_cols)
        y = df[target_col].to_numpy(dtype=int)

        candidate_depths = candidate_depths or [None, 5, 10, 15, 20]
        scorer = make_scorer(roc_auc_score, needs_proba=True)
        best_depth, best_score = None, -np.inf

        for depth in candidate_depths:
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=depth,
                criterion="gini",
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
            mean_auc = cross_val_score(clf, X, y, cv=cv, scoring=scorer).mean()
            if mean_auc > best_score:
                best_score = mean_auc
                best_depth = depth

        self.max_depth = best_depth
        return best_depth

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return the probability of the positive class (VF).

        Parameters
        ----------
        df : pd.DataFrame
            Feature table with the same columns used during :meth:`fit`.

        Returns
        -------
        np.ndarray
            Shape (N,) with values in [0, 1].

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self._clf is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self._clf.predict_proba(self._to_array(df))[:, 1]

    def feature_importance(self) -> pd.Series:
        """Return Gini importance per feature as a sorted pd.Series.

        Returns
        -------
        pd.Series
            Index = feature names, values = Gini importance, sorted descending.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self._clf is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        names = self._feature_cols or [
            f"feat_{i}" for i in range(len(self._clf.feature_importances_))
        ]
        return pd.Series(self._clf.feature_importances_, index=names).sort_values(
            ascending=False
        )

    def shap_values(
        self,
        df: pd.DataFrame,
        name_map: Optional[Dict[str, str]] = None,
    ):
        """Compute SHAP values for df using shap.TreeExplainer.

        Parameters
        ----------
        df : pd.DataFrame
            Feature table with the same columns used during :meth:`fit`.
        name_map : dict of str to str, optional
            Display-name overrides mapping raw feature names to plot labels.
            Defaults to reference.shap.SHAP_FEATURE_NAME_MAP.

        Returns
        -------
        shap.Explanation
            Shape (N, num_features, 2).
            Slice [:, :, 1] for the VF positive class.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self._clf is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        from fibrillate.explain.shap import compute_shap_values

        return compute_shap_values(
            self._clf,
            self._to_array(df),
            feature_names=self._feature_cols,
            name_map=name_map,
        )
