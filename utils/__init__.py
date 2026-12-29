"""Reusable utilities for the OpenADMET x Phare Bio ADMET Blind Challenge.

Modules
-------
- ``data``: Dataset downloading/caching, target transforms (log10/linear), and EDA summaries.
- ``splits``: Competition-faithful Taylor-Butina cluster & Murcko scaffold CV splits.
- ``featurization``: SMILES standardization, ECFP/MACCS fingerprints, and RDKit 2D descriptors.
- ``postprocessing``: MCC threshold/probability optimization for hERG and validated submission export.
- ``cv``: Fast OOF scoring (MA-RAE / MCC), official bootstrapped scoring wrapper, and experiment logging.
"""

from .cv import log_experiment, quick_score_oof, score_oof_official
from .data import (
    HF_DATASET_REPO,
    HERG_CONTINUOUS_COL,
    HERG_THRESHOLDS,
    forward_transform_targets,
    herg_inhibition_to_tier,
    inverse_transform_targets,
    load_dataset,
    summarize_coverage,
)
from .featurization import (
    build_feature_matrix,
    compute_maccs_keys,
    compute_morgan_fingerprints,
    compute_rdkit_descriptors,
    standardize_smiles,
)
from .postprocessing import (
    apply_class_multipliers,
    build_and_validate_submission,
    optimize_class_multipliers,
    optimize_herg_thresholds,
    thresholds_to_tiers,
)
from .splits import (
    butina_cluster_ids,
    get_butina_kfold_splits,
    get_murcko_scaffold_groups,
)
from .submission import (
    CHALLENGE_SPACE_URL,
    DIRECT_SPACE_URL,
    SubmissionMetadata,
    SubmissionPackage,
    prepare_submission,
    submit_via_portal,
    upload_report_to_hf,
)

__all__ = [
    "HF_DATASET_REPO",
    "HERG_CONTINUOUS_COL",
    "HERG_THRESHOLDS",
    "load_dataset",
    "summarize_coverage",
    "forward_transform_targets",
    "inverse_transform_targets",
    "herg_inhibition_to_tier",
    "butina_cluster_ids",
    "get_murcko_scaffold_groups",
    "get_butina_kfold_splits",
    "standardize_smiles",
    "compute_morgan_fingerprints",
    "compute_maccs_keys",
    "compute_rdkit_descriptors",
    "build_feature_matrix",
    "thresholds_to_tiers",
    "optimize_herg_thresholds",
    "apply_class_multipliers",
    "optimize_class_multipliers",
    "build_and_validate_submission",
    "quick_score_oof",
    "score_oof_official",
    "log_experiment",
    "CHALLENGE_SPACE_URL",
    "DIRECT_SPACE_URL",
    "SubmissionMetadata",
    "SubmissionPackage",
    "prepare_submission",
    "submit_via_portal",
    "upload_report_to_hf",
]
