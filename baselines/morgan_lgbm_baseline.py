"""5-fold Taylor-Butina CV LightGBM baseline for the OpenADMET x Phare Bio Challenge.

Method summary
--------------
- **Validation**: 5-fold Taylor-Butina cluster CV (2,048-bit ECFP4, Tanimoto >= 0.35),
  matching the official train/test chemical-series split.
- **Features**: Morgan count fingerprints (ECFP4, 2,048-bit) + MACCS keys (167-bit) +
  ADMET-focused 2D RDKit descriptors (incl. TPSA, MolLogP, formal charge, QED).
- **Track 1 (ADME & RPTEC Regression)**:
  Per-endpoint ``LGBMRegressor(objective="regression_l1")`` aligned with the L1-based
  MA-RAE metric, trained in log10 space for ``HLM_CLint``, ``MDCK-MDR1_Papp``, and
  ``PPB_fu``, and linear space for ``RPTEC_Cytotoxicity``.
- **Track 2 (hERG Classification)**:
  Trains ``LGBMRegressor`` on the continuous ``hERG_Inhibition`` (% at 10 uM) target
  to preserve ordinal signal, then optimizes two decision thresholds on OOF predictions
  to maximize multiclass **MCC**.

Usage
-----
    python baselines/morgan_lgbm_baseline.py --track regression
    python baselines/morgan_lgbm_baseline.py --track classification
    python baselines/morgan_lgbm_baseline.py --track both
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

# Allow running directly via `python baselines/morgan_lgbm_baseline.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.config import REGRESSION_ENDPOINTS
from utils import (
    HERG_CONTINUOUS_COL,
    SubmissionMetadata,
    build_and_validate_submission,
    build_feature_matrix,
    forward_transform_targets,
    get_butina_kfold_splits,
    inverse_transform_targets,
    load_dataset,
    log_experiment,
    optimize_herg_thresholds,
    prepare_submission,
    quick_score_oof,
    summarize_coverage,
    thresholds_to_tiers,
)


def _lgbm_reg_params(seed: int = 42) -> dict[str, object]:
    return {
        "objective": "regression_l1",
        "metric": "mae",
        "learning_rate": 0.03,
        "n_estimators": 2000,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }


def run_regression_track(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: np.ndarray,
    X_test: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    report_url: str = "",
) -> Path:
    """Train 5-fold Butina CV LGBM models for Track 1 and save validated parquet."""
    train_transformed = forward_transform_targets(train_df)
    oof_log = pd.DataFrame(
        {
            "SMILES": train_df["SMILES"],
            "Molecule_Name": train_df["Molecule_Name"],
        }
    )
    test_log = pd.DataFrame(
        {
            "SMILES": test_df["SMILES"],
            "Molecule_Name": test_df["Molecule_Name"],
        }
    )

    for ep in REGRESSION_ENDPOINTS:
        y_all = train_transformed[ep].to_numpy(dtype=float)
        oof_pred = np.full(len(train_df), np.nan, dtype=float)
        test_pred_folds = np.zeros(len(test_df), dtype=float)

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            tr_mask = ~np.isnan(y_all[tr_idx])
            va_mask = ~np.isnan(y_all[va_idx])
            tr_valid = tr_idx[tr_mask]
            va_valid = va_idx[va_mask]

            model = lgb.LGBMRegressor(**_lgbm_reg_params(seed=42 + fold_idx))
            model.fit(
                X_train[tr_valid],
                y_all[tr_valid],
                eval_set=[(X_train[va_valid], y_all[va_valid])],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            oof_pred[va_idx] = model.predict(X_train[va_idx])
            test_pred_folds += model.predict(X_test) / len(splits)

        oof_log[ep] = oof_pred
        test_log[ep] = test_pred_folds
        print(f"[Regression] Finished 5-fold CV for {ep}")

    # Invert log10 predictions back to linear units with safe positive floor.
    clip_bounds = {
        "PPB_fu": (1e-4, 1.0),
        "RPTEC_Cytotoxicity": (-5.0, 105.0),
    }
    oof_linear = inverse_transform_targets(oof_log, clip_bounds=clip_bounds)
    test_linear = inverse_transform_targets(test_log, clip_bounds=clip_bounds)

    scores = quick_score_oof(oof_linear, train_df, track="regression")
    print("\n=== Track 1 (Regression) 5-Fold Butina CV Scores ===")
    print(scores.to_string())

    sub_path = output_dir / "regression_morgan_lgbm.parquet"
    _, is_valid, errors = build_and_validate_submission(
        test_df, test_linear, sub_path, track="regression"
    )
    if not is_valid:
        raise RuntimeError(f"Regression submission failed validation: {errors}")

    pkg = prepare_submission(
        sub_path,
        track="regression",
        test_df=test_df,
        metadata=SubmissionMetadata(
            track="regression",
            alias="bocch156_morgan_lgbm",
            open_source_code=True,
            model_report_link=report_url,
        ),
    )
    print(f"\n[Regression] Validated submission saved to: {pkg.file_path}")

    log_experiment(
        name="morgan_maccs_desc_lgbm_l1",
        track="regression",
        primary_metric=float(scores.loc["MA", "RAE"]),
        metrics={ep: float(scores.loc[ep, "RAE"]) for ep in [*REGRESSION_ENDPOINTS, "MA"]},
        params={"cv": "5-fold Taylor-Butina (0.35)", "objective": "regression_l1"},
        submission_path=str(pkg.file_path),
    )
    return pkg.file_path


def run_classification_track(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: np.ndarray,
    X_test: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
    report_url: str = "",
) -> Path:
    """Train 5-fold Butina CV continuous hERG regressor + OOF MCC threshold tuning."""
    y_cont = train_df[HERG_CONTINUOUS_COL].to_numpy(dtype=float)
    y_tier = train_df["hERG_Tier"].to_numpy(dtype=float)

    oof_cont = np.full(len(train_df), np.nan, dtype=float)
    test_cont = np.zeros(len(test_df), dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_valid = tr_idx[~np.isnan(y_cont[tr_idx])]
        va_valid = va_idx[~np.isnan(y_cont[va_idx])]

        model = lgb.LGBMRegressor(**_lgbm_reg_params(seed=142 + fold_idx))
        model.fit(
            X_train[tr_valid],
            y_cont[tr_valid],
            eval_set=[(X_train[va_valid], y_cont[va_valid])],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        oof_cont[va_idx] = model.predict(X_train[va_idx])
        test_cont += model.predict(X_test) / len(splits)

    valid_tier = ~np.isnan(y_tier)
    (t1, t2), best_mcc = optimize_herg_thresholds(
        y_tier[valid_tier].astype(int), oof_cont[valid_tier]
    )
    print(f"\n[Classification] Optimized hERG thresholds: ({t1:.2f}, {t2:.2f}) -> OOF MCC={best_mcc:.4f}")

    oof_df = pd.DataFrame(
        {
            "SMILES": train_df["SMILES"],
            "Molecule_Name": train_df["Molecule_Name"],
            "hERG_Tier": thresholds_to_tiers(oof_cont, t1, t2),
        }
    )
    scores = quick_score_oof(oof_df, train_df, track="classification")
    print("\n=== Track 2 (hERG Classification) 5-Fold Butina CV Scores ===")
    print(scores.to_string())

    test_tiers = thresholds_to_tiers(test_cont, t1, t2)
    sub_path = output_dir / "classification_herg_lgbm.parquet"
    _, is_valid, errors = build_and_validate_submission(
        test_df, {"hERG_Tier": test_tiers}, sub_path, track="classification"
    )
    if not is_valid:
        raise RuntimeError(f"Classification submission failed validation: {errors}")

    pkg = prepare_submission(
        sub_path,
        track="classification",
        test_df=test_df,
        metadata=SubmissionMetadata(
            track="classification",
            alias="bocch156_morgan_lgbm",
            open_source_code=True,
            model_report_link=report_url,
        ),
    )
    print(f"\n[Classification] Validated submission saved to: {pkg.file_path}")

    log_experiment(
        name="morgan_maccs_desc_lgbm_herg_reg_thresh",
        track="classification",
        primary_metric=float(scores.loc["hERG_Tier", "MCC"]),
        metrics={
            "MCC": float(scores.loc["hERG_Tier", "MCC"]),
            "Accuracy": float(scores.loc["hERG_Tier", "Accuracy"]),
            "F1_macro": float(scores.loc["hERG_Tier", "F1_macro"]),
            "thresholds": [round(t1, 3), round(t2, 3)],
        },
        params={"cv": "5-fold Taylor-Butina (0.35)", "mode": "continuous_reg + mcc_thresh"},
        submission_path=str(pkg.file_path),
    )
    return pkg.file_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Morgan+MACCS+RDKit LightGBM baseline.")
    parser.add_argument(
        "--track",
        choices=["regression", "classification", "both"],
        default="regression",
        help="Which challenge track(s) to train and generate submissions for.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Output directory.")
    parser.add_argument("--report-url", default="", help="Optional Model Report Link.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_df = load_dataset("train")
    test_df = load_dataset("test")
    print(summarize_coverage(train_df).to_string(index=False))

    print("\nComputing 5-fold Taylor-Butina cluster splits (ECFP4 2048-bit, Tanimoto >= 0.35)...")
    splits, clusters = get_butina_kfold_splits(
        train_df, n_splits=5, stratify_col="hERG_Tier", tanimoto_cutoff=0.35
    )
    print(f"Found {len(np.unique(clusters))} Butina clusters across {len(train_df)} train compounds.")

    print("\nBuilding Morgan count FP + MACCS + ADMET 2D descriptor feature matrices...")
    X_train, feat_names = build_feature_matrix(train_df["SMILES"])
    X_test, _ = build_feature_matrix(test_df["SMILES"])
    print(f"Feature matrix shapes: X_train={X_train.shape}, X_test={X_test.shape} ({len(feat_names)} features)")

    if args.track in ("regression", "both"):
        run_regression_track(
            train_df, test_df, X_train, X_test, splits, output_dir, report_url=args.report_url
        )

    if args.track in ("classification", "both"):
        run_classification_track(
            train_df, test_df, X_train, X_test, splits, output_dir, report_url=args.report_url
        )


if __name__ == "__main__":
    main()
