"""Dataset loading, local caching, and target transforms for the Phare Challenge."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from evaluation.config import (
    CLASSIFICATION_ENDPOINTS,
    LOG10_ENDPOINTS,
    REGRESSION_ENDPOINTS,
)

HF_DATASET_REPO = "openadmet/pharebio-challenge-train-test"
DATASET_FILES: dict[str, str] = {
    "train": "pharebio-challenge-TRAIN.csv",
    "train_raw": "pharebio-challenge-TRAIN_raw.csv",
    "test": "pharebio-challenge-TEST-BLINDED.csv",
}

HERG_CONTINUOUS_COL = "hERG_Inhibition"
HERG_THRESHOLDS = (30.0, 70.0)


def load_dataset(
    split: Literal["train", "train_raw", "test"] = "train",
    cache_dir: Path | str = "data",
    force_download: bool = False,
) -> pd.DataFrame:
    """Load a Phare Challenge dataset split from local cache or Hugging Face.

    Parameters
    ----------
    split : {"train", "train_raw", "test"}
        Which dataset file to load.
    cache_dir : Path | str
        Local directory for caching downloaded CSV files.
    force_download : bool
        If True, re-download from Hugging Face even if cached locally.

    Returns
    -------
    pd.DataFrame
        Loaded dataset split.
    """
    if split not in DATASET_FILES:
        raise ValueError(
            f"Unknown split {split!r}; expected one of {sorted(DATASET_FILES)}."
        )

    filename = DATASET_FILES[split]
    cache_path = Path(cache_dir) / filename

    if cache_path.exists() and not force_download:
        return pd.read_csv(cache_path)

    hf_uri = f"hf://datasets/{HF_DATASET_REPO}/{filename}"
    try:
        df = pd.read_csv(hf_uri)
    except Exception:
        # Fallback to direct HTTPS resolve URL if fsspec/huggingface_hub isn't configured.
        https_url = (
            f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main/{filename}"
        )
        df = pd.read_csv(https_url)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def summarize_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize non-null counts, coverage fraction, and basic stats per endpoint."""
    endpoints = [*REGRESSION_ENDPOINTS, HERG_CONTINUOUS_COL, *CLASSIFICATION_ENDPOINTS]
    rows = []
    n_total = len(df)
    for col in endpoints:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        entry: dict[str, object] = {
            "endpoint": col,
            "n_non_null": int(len(series)),
            "coverage": round(len(series) / n_total, 4) if n_total else 0.0,
            "log10_scored": col in LOG10_ENDPOINTS,
        }
        if pd.api.types.is_numeric_dtype(series) and len(series) > 0:
            entry.update(
                {
                    "min": float(series.min()),
                    "median": float(series.median()),
                    "mean": float(series.mean()),
                    "max": float(series.max()),
                }
            )
        rows.append(entry)
    return pd.DataFrame(rows)


def forward_transform_targets(
    df: pd.DataFrame,
    endpoints: tuple[str, ...] | list[str] = tuple(REGRESSION_ENDPOINTS),
    log10_endpoints: tuple[str, ...] = LOG10_ENDPOINTS,
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Transform regression targets into the scoring scale (log10 for log10_endpoints).

    NaN values are preserved so multi-task or per-endpoint masking remains intact.
    """
    out = df.copy()
    for col in endpoints:
        if col not in out.columns:
            continue
        if col in log10_endpoints:
            vals = out[col].to_numpy(dtype=float)
            mask = ~np.isnan(vals)
            if (vals[mask] <= 0).any():
                raise ValueError(
                    f"Endpoint '{col}' has non-positive values; cannot apply log10."
                )
            transformed = np.full_like(vals, np.nan, dtype=float)
            transformed[mask] = np.log10(np.maximum(vals[mask], eps))
            out[col] = transformed
    return out


def inverse_transform_targets(
    df: pd.DataFrame,
    endpoints: tuple[str, ...] | list[str] = tuple(REGRESSION_ENDPOINTS),
    log10_endpoints: tuple[str, ...] = LOG10_ENDPOINTS,
    min_positive: float = 1e-6,
    clip_bounds: dict[str, tuple[float | None, float | None]] | None = None,
) -> pd.DataFrame:
    """Invert log10-transformed predictions back to linear submission units.

    Parameters
    ----------
    df : pd.DataFrame
        Predictions in modeling scale (log10 for ``log10_endpoints``).
    endpoints : sequence of str
        Endpoint columns to invert.
    log10_endpoints : tuple[str, ...]
        Endpoints that were modeled in log10 space.
    min_positive : float
        Floor applied to log10-scored endpoints after ``10 ** x`` so every linear
        prediction is strictly positive as required by the submission portal.
    clip_bounds : dict[str, tuple[float | None, float | None]] | None
        Optional per-endpoint ``(low, high)`` linear-space clipping bounds, e.g.
        ``{"PPB_fu": (1e-4, 1.0), "RPTEC_Cytotoxicity": (0.0, 100.0)}``.
    """
    out = df.copy()
    for col in endpoints:
        if col not in out.columns:
            continue
        vals = out[col].to_numpy(dtype=float)
        if col in log10_endpoints:
            vals = np.power(10.0, vals)
            vals = np.maximum(vals, min_positive)
        if clip_bounds and col in clip_bounds:
            lo, hi = clip_bounds[col]
            if lo is not None or hi is not None:
                vals = np.clip(vals, a_min=lo, a_max=hi)
        out[col] = vals
    return out


def herg_inhibition_to_tier(
    inhibition: np.ndarray | pd.Series,
    low_cutoff: float = HERG_THRESHOLDS[0],
    high_cutoff: float = HERG_THRESHOLDS[1],
) -> np.ndarray:
    """Convert continuous hERG % inhibition at 10 uM into 3-tier integer labels.

    - ``0``: ``< low_cutoff`` (default < 30%)
    - ``1``: ``low_cutoff <= x < high_cutoff`` (default 30% to < 70%)
    - ``2``: ``>= high_cutoff`` (default >= 70%)
    """
    vals = np.asarray(inhibition, dtype=float)
    return np.digitize(vals, bins=[low_cutoff, high_cutoff]).astype(int)
