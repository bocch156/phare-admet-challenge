# OpenADMET x Phare Bio Baseline Report (`baseline/morgan-lgbm`)

## Method Overview
- **Cross-Validation**: 5-fold **Taylor–Butina cluster CV** (2,048-bit ECFP4, Tanimoto ≥ 0.35; 2,083 clusters across 6,509 training molecules), mirroring the official blind test split.
- **Molecular Representation (2,246 features)**:
  - Morgan count fingerprints (ECFP4, radius=2, 2,048 bits, chirality enabled)
  - MACCS structural keys (167 bits)
  - 31 ADMET-relevant 2D RDKit physicochemical descriptors (incl. `MolWt`, `MolLogP`, `TPSA`, `HBD`/`HBA`, `FractionCSP3`, `QED`, `FormalCharge`, `AbsFormalCharge`)
- **Track 1 — ADME & RPTEC Regression**:
  - Per-endpoint `LGBMRegressor(objective="regression_l1")` (aligned with L1-based MA-RAE), trained on `log10`-transformed targets for `HLM_CLint`, `MDCK-MDR1_Papp`, `PPB_fu`, and linear scale for `RPTEC_Cytotoxicity`.
  - Test predictions averaged across 5 folds and inverted back to linear units (`10 ** y`) with positive floor + physical range clipping.
- **Track 2 — hERG Classification**:
  - `LGBMRegressor(objective="regression_l1")` trained on continuous `hERG_Inhibition` (% at 10 µM) to preserve ordinal potency information.
  - Two decision thresholds optimized on OOF predictions to maximize multiclass **MCC**: `(27.13, 53.80)`.

## 5-Fold Taylor–Butina CV Results

### Track 1: ADME & RPTEC Regression
| Endpoint | N | RAE ↓ | MAE ↓ | R² ↑ | Spearman ρ ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `HLM_CLint` | 3,629 | 0.8656 | 0.3026 | 0.1919 | 0.4474 |
| `MDCK-MDR1_Papp` | 1,961 | 0.7221 | 0.4009 | 0.2884 | 0.6122 |
| `PPB_fu` | 4,226 | 0.5903 | 0.3010 | 0.4964 | 0.7554 |
| `RPTEC_Cytotoxicity` | 5,698 | 0.8451 | 15.4119 | 0.1544 | 0.3943 |
| **MA (Primary)** | **15,514** | **0.7558** | 4.1041 | 0.2828 | 0.5523 |

### Track 2: hERG Classification
| Endpoint | N | MCC ↑ | Accuracy ↑ | Macro F1 ↑ | Thresholds |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `hERG_Tier` | 6,479 | **0.4952** | 0.7495 | 0.6409 | `(27.13, 53.80)` |

## Repository Layout
- `utils/`: Reusable data loading/caching, Taylor–Butina CV splits, RDKit featurization, MCC post-processing, fast OOF scoring, and submission validation/portal helper (`utils/submission.py`).
- `baselines/morgan_lgbm_baseline.py`: End-to-end training, CV evaluation, and validated `.parquet` submission generator.
