"""Fast OOF scoring, official bootstrap wrapper, and lightweight experiment logging."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, r2_score

from evaluation import score_submission
from evaluation.config import (
    CLASSIFICATION_ENDPOINTS,
    LOG10_ENDPOINTS,
    REGRESSION_ENDPOINTS,
)
from evaluation.custom_scoring_functions import rae


def quick_score_oof(
    oof_predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    track: Literal["regression", "classification"] = "regression",
) -> pd.DataFrame:
    """Compute exact point-estimate metrics (no bootstrap) for fast iteration.

    Predictions and ground truth must both be in **linear** units (same schema as
    ``evaluation.score_submission``).
    """
    merged = oof_predictions.merge(
        ground_truth, on="Molecule_Name", suffixes=("_pred", "_true"), how="inner"
    )

    if track == "regression":
        rows = []
        for ep in REGRESSION_ENDPOINTS:
            y_true = merged[f"{ep}_true"].to_numpy(dtype=float)
            y_pred = merged[f"{ep}_pred"].to_numpy(dtype=float)
            mask = ~np.isnan(y_true)
            y_true, y_pred = y_true[mask], y_pred[mask]
            if np.isnan(y_pred).any():
                raise ValueError(f"NaN found in OOF predictions for '{ep}'.")
            if ep in LOG10_ENDPOINTS:
                y_true = np.log10(y_true)
                y_pred = np.log10(y_pred)
            sp = spearmanr(y_true, y_pred).statistic
            rows.append(
                {
                    "Endpoint": ep,
                    "N": int(len(y_true)),
                    "RAE": float(rae(y_true, y_pred)),
                    "MAE": float(np.mean(np.abs(y_true - y_pred))),
                    "R2": float(r2_score(y_true, y_pred)),
                    "Spearman_R": 0.0 if not np.isfinite(sp) else float(sp),
                }
            )
        res = pd.DataFrame(rows).set_index("Endpoint")
        macro = res[["RAE", "MAE", "R2", "Spearman_R"]].mean()
        macro["N"] = int(res["N"].sum())
        res.loc["MA"] = macro
        return res

    if track == "classification":
        ep = CLASSIFICATION_ENDPOINTS[0]
        y_true = merged[f"{ep}_true"]
        y_pred = merged[f"{ep}_pred"]
        mask = ~pd.isna(y_true)
        y_true_i = y_true[mask].astype(int).to_numpy()
        y_pred_i = y_pred[mask].astype(int).to_numpy()
        return pd.DataFrame(
            [
                {
                    "Endpoint": ep,
                    "N": int(len(y_true_i)),
                    "MCC": float(matthews_corrcoef(y_true_i, y_pred_i)),
                    "Accuracy": float(accuracy_score(y_true_i, y_pred_i)),
                    "F1_macro": float(
                        f1_score(y_true_i, y_pred_i, average="macro", zero_division=0)
                    ),
                }
            ]
        ).set_index("Endpoint")

    raise ValueError(f"Unknown track {track!r}; expected 'regression' or 'classification'.")


def score_oof_official(
    oof_predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    track: Literal["regression", "classification"] = "regression",
    n_bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    """Thin wrapper around the official ``evaluation.score_submission``."""
    return score_submission(
        oof_predictions,
        ground_truth,
        track=track,
        n_bootstrap_samples=n_bootstrap_samples,
    )


def log_experiment(
    name: str,
    track: Literal["regression", "classification"],
    primary_metric: float,
    metrics: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    submission_path: str | None = None,
    log_file: Path | str = "outputs/experiments.jsonl",
) -> dict[str, Any]:
    """Append an experiment record to a JSONL log file for easy tracking."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "name": name,
        "track": track,
        "primary_metric_name": "MA-RAE" if track == "regression" else "MCC",
        "primary_metric": float(primary_metric),
        "metrics": metrics or {},
        "params": params or {},
        "submission_path": submission_path,
    }
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
