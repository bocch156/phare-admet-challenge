"""Post-processing helpers: hERG MCC optimization and validated submission export."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import matthews_corrcoef

from evaluation.config import (
    CLASSIFICATION_ENDPOINTS,
    IDENTIFIER_COLUMNS,
    LOG10_ENDPOINTS,
    REGRESSION_ENDPOINTS,
)
from validation import (
    validate_classification_submission,
    validate_regression_submission,
)


def thresholds_to_tiers(
    scores: np.ndarray | pd.Series,
    t1: float,
    t2: float,
) -> np.ndarray:
    """Map continuous hERG inhibition predictions to integer tiers {0, 1, 2}."""
    lo, hi = (t1, t2) if t1 <= t2 else (t2, t1)
    return np.digitize(np.asarray(scores, dtype=float), bins=[lo, hi]).astype(int)


def optimize_herg_thresholds(
    y_true_tier: np.ndarray | pd.Series,
    y_continuous_pred: np.ndarray | pd.Series,
    init_thresholds: tuple[float, float] = (30.0, 70.0),
    grid_points: int = 25,
) -> tuple[tuple[float, float], float]:
    """Find ``(t1, t2)`` thresholds maximizing multiclass MCC on OOF predictions.

    Useful when training a regression model on ``hERG_Inhibition`` and converting
    its predictions into ``hERG_Tier`` for Track 2.
    """
    y_true = np.asarray(y_true_tier, dtype=int)
    y_pred = np.asarray(y_continuous_pred, dtype=float)
    valid = ~np.isnan(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    # Coarse grid search over quantiles to avoid local optima.
    quantiles = np.linspace(0.1, 0.9, grid_points)
    candidates = np.unique(np.quantile(y_pred, quantiles))
    best_t = init_thresholds
    best_mcc = float(matthews_corrcoef(y_true, thresholds_to_tiers(y_pred, *best_t)))

    for i, t1 in enumerate(candidates):
        for t2 in candidates[i + 1 :]:
            mcc = float(matthews_corrcoef(y_true, thresholds_to_tiers(y_pred, t1, t2)))
            if mcc > best_mcc:
                best_mcc = mcc
                best_t = (float(t1), float(t2))

    # Local Nelder-Mead refinement around best grid point.
    def neg_mcc(params: np.ndarray) -> float:
        t1, t2 = float(params[0]), float(params[1])
        if t1 >= t2:
            return 1.0
        return -float(matthews_corrcoef(y_true, thresholds_to_tiers(y_pred, t1, t2)))

    res = minimize(neg_mcc, x0=np.array(best_t), method="Nelder-Mead")
    refined_t = (float(res.x[0]), float(res.x[1]))
    if refined_t[0] < refined_t[1]:
        refined_mcc = float(
            matthews_corrcoef(y_true, thresholds_to_tiers(y_pred, *refined_t))
        )
        if refined_mcc > best_mcc:
            best_t, best_mcc = refined_t, refined_mcc

    return best_t, best_mcc


def apply_class_multipliers(
    proba: np.ndarray,
    multipliers: np.ndarray | tuple[float, float, float],
) -> np.ndarray:
    """Apply per-class probability multipliers and return argmax class labels."""
    scaled = np.asarray(proba, dtype=float) * np.asarray(multipliers, dtype=float)
    return np.argmax(scaled, axis=1).astype(int)


def optimize_class_multipliers(
    y_true_tier: np.ndarray | pd.Series,
    oof_proba: np.ndarray,
    n_random_restarts: int = 20,
    random_state: int = 42,
) -> tuple[np.ndarray, float]:
    """Optimize 3-class probability multipliers to maximize multiclass MCC.

    Because ``hERG_Tier`` is imbalanced (~67% / 17% / 16%), tuning class
    multipliers on OOF predicted probabilities often improves MCC over raw argmax.
    """
    y_true = np.asarray(y_true_tier, dtype=int)
    proba = np.asarray(oof_proba, dtype=float)
    if proba.ndim != 2 or proba.shape[1] != 3:
        raise ValueError(f"Expected oof_proba shape (N, 3), got {proba.shape}.")

    def neg_mcc(weights: np.ndarray) -> float:
        if (weights <= 0).any():
            return 1.0
        preds = apply_class_multipliers(proba, weights)
        return -float(matthews_corrcoef(y_true, preds))

    rng = np.random.default_rng(random_state)
    best_w = np.ones(3, dtype=float)
    best_mcc = float(matthews_corrcoef(y_true, apply_class_multipliers(proba, best_w)))

    starts = [np.ones(3), np.array([1.0, 2.0, 2.0]), np.array([0.7, 1.5, 1.5])]
    starts.extend(rng.uniform(0.3, 3.0, size=(n_random_restarts, 3)))

    for x0 in starts:
        res = minimize(neg_mcc, x0=x0, method="Nelder-Mead")
        w = np.abs(res.x)
        w = w / (w.mean() + 1e-12)
        mcc = float(matthews_corrcoef(y_true, apply_class_multipliers(proba, w)))
        if mcc > best_mcc:
            best_mcc = mcc
            best_w = w

    return best_w, best_mcc


def build_and_validate_submission(
    test_df: pd.DataFrame,
    predictions: dict[str, np.ndarray | pd.Series] | pd.DataFrame,
    output_path: Path | str,
    track: Literal["regression", "classification"] = "regression",
    min_positive: float = 1e-6,
) -> tuple[pd.DataFrame, bool, list[str]]:
    """Assemble a submission file in exact portal schema and validate it locally.

    Parameters
    ----------
    test_df : pd.DataFrame
        Blinded test DataFrame containing ``SMILES`` and ``Molecule_Name``.
    predictions : dict or pd.DataFrame
        Predicted values in **linear** units (for regression) or integer tiers
        ``{0, 1, 2}`` (for classification), aligned row-for-row with ``test_df``.
    output_path : Path | str
        Destination ``.parquet`` (preferred) or ``.csv`` file path.
    track : {"regression", "classification"}
        Challenge track.
    min_positive : float
        Safety floor for ``LOG10_ENDPOINTS`` to guarantee strictly ``> 0``.

    Returns
    -------
    sub_df : pd.DataFrame
        The assembled submission DataFrame.
    is_valid : bool
        Result of the official local validator.
    errors : list[str]
        Any validation error messages (empty when ``is_valid`` is True).
    """
    endpoints = (
        list(REGRESSION_ENDPOINTS)
        if track == "regression"
        else list(CLASSIFICATION_ENDPOINTS)
    )

    sub_df = test_df[list(IDENTIFIER_COLUMNS)].copy().reset_index(drop=True)
    for col in endpoints:
        vals = (
            predictions[col].to_numpy()
            if isinstance(predictions, pd.DataFrame)
            else np.asarray(predictions[col])
        )
        if len(vals) != len(sub_df):
            raise ValueError(
                f"Length mismatch for '{col}': got {len(vals)}, expected {len(sub_df)}."
            )
        if track == "classification":
            sub_df[col] = np.asarray(vals, dtype=int)
        else:
            vals = np.asarray(vals, dtype=float)
            if col in LOG10_ENDPOINTS:
                vals = np.maximum(vals, min_positive)
            sub_df[col] = vals

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        sub_df.to_parquet(path, index=False)
    elif path.suffix.lower() == ".csv":
        sub_df.to_csv(path, index=False)
    else:
        raise ValueError(f"Output path must end with .parquet or .csv, got {path.suffix!r}.")

    expected_ids = set(test_df["Molecule_Name"].astype(str))
    if track == "regression":
        is_valid, errors = validate_regression_submission(
            path, expected_ids=expected_ids
        )
    else:
        is_valid, errors = validate_classification_submission(
            path, expected_ids=expected_ids
        )

    return sub_df, is_valid, errors
