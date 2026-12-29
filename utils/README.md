# `utils` — OpenADMET x Phare Bio Challenge Helpers

Reusable utilities built on top of the official [`evaluation/`](../evaluation) and [`validation/`](../validation) packages.

## Modules

| Module | What it provides |
| :--- | :--- |
| `utils.data` | Load & cache `train` / `train_raw` / `test` from Hugging Face, coverage summary, `log10` / linear target transforms, and `hERG_Inhibition -> hERG_Tier` mapping. |
| `utils.splits` | Competition-faithful **Taylor–Butina cluster CV** (2,048-bit ECFP4, Tanimoto ≥ 0.35) and faster Bemis–Murcko scaffold splits. |
| `utils.featurization` | SMILES canonicalization/salt-stripping, Morgan (ECFP) bit/count fingerprints, MACCS keys, and ADMET-focused 2D RDKit descriptors. |
| `utils.postprocessing` | OOF **MCC** threshold & class-multiplier optimization for `hERG_Tier`, plus `build_and_validate_submission()` (auto-validates via `validation/` before upload). |
| `utils.cv` | Fast point-estimate OOF scoring (`quick_score_oof`), official bootstrapped scorer wrapper (`score_oof_official`), and JSONL experiment logging (`log_experiment`). |
| `utils.submission` | Structured submission metadata, strict pre-upload local validation (`prepare_submission`), guided portal launcher + receipt logger (`submit_via_portal`), and optional HF report upload (`upload_report_to_hf`). |

## Quick Start

```python
from utils import (
    load_dataset,
    summarize_coverage,
    forward_transform_targets,
    inverse_transform_targets,
    get_butina_kfold_splits,
    build_feature_matrix,
    quick_score_oof,
    build_and_validate_submission,
)

# 1. Load and cache datasets locally under data/
train_df = load_dataset("train")
test_df = load_dataset("test")
print(summarize_coverage(train_df))

# 2. Competition-faithful Taylor-Butina 5-fold CV
splits, clusters = get_butina_kfold_splits(
    train_df, n_splits=5, stratify_col="hERG_Tier", tanimoto_cutoff=0.35
)

# 3. Extract Morgan count FP + MACCS + ADMET 2D descriptors
X_train, feat_names = build_feature_matrix(train_df["SMILES"])
X_test, _ = build_feature_matrix(test_df["SMILES"])

# 4. Transform regression targets to log10 scoring scale (for HLM, MDCK, PPB)
train_log = forward_transform_targets(train_df)

# ... train your model, invert predictions with inverse_transform_targets(...) ...

# 5. Fast OOF check + validated submission export
# print(quick_score_oof(oof_df, train_df, track="regression"))
# sub_df, is_valid, errors = build_and_validate_submission(
#     test_df, test_preds, "outputs/reg_sub.parquet", track="regression"
# )
```
