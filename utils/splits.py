"""Competition-faithful chemical-series CV splits (Taylor-Butina & Murcko)."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def _morgan_bit_fps(
    smiles_list: Iterable[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> list[DataStructs.ExplicitBitVect]:
    """Compute RDKit ExplicitBitVect Morgan fingerprints (ECFP4 by default)."""
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        use_gen = True
    except ImportError:
        gen = None
        use_gen = False

    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            fps.append(DataStructs.ExplicitBitVect(n_bits))
        elif use_gen:
            fps.append(gen.GetFingerprint(mol))
        else:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
    return fps


def butina_cluster_ids(
    smiles_list: Iterable[str],
    radius: int = 2,
    n_bits: int = 2048,
    tanimoto_cutoff: float = 0.35,
) -> np.ndarray:
    """Assign Taylor-Butina cluster IDs mirroring the Phare Challenge train/test split.

    The official split uses 2,048-bit ECFP4 (radius=2) with Tanimoto >= 0.35
    (distance cutoff = 1 - 0.35 = 0.65).

    Parameters
    ----------
    smiles_list : Iterable[str]
        Input SMILES strings.
    radius : int
        Morgan fingerprint radius (2 = ECFP4).
    n_bits : int
        Fingerprint bit length (2048).
    tanimoto_cutoff : float
        Minimum Tanimoto similarity to be considered neighbors in Butina clustering.

    Returns
    -------
    np.ndarray
        Integer cluster ID per molecule, ordered by descending cluster size.
    """
    fps = _morgan_bit_fps(smiles_list, radius=radius, n_bits=n_bits)
    n = len(fps)
    if n == 0:
        return np.array([], dtype=int)

    dists: list[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)

    dist_cutoff = 1.0 - tanimoto_cutoff
    clusters = Butina.ClusterData(dists, n, dist_cutoff, isDistData=True)

    cluster_ids = np.full(n, -1, dtype=int)
    for cid, members in enumerate(clusters):
        for idx in members:
            cluster_ids[idx] = cid
    return cluster_ids


def get_murcko_scaffold_groups(
    smiles_list: Iterable[str],
    include_chirality: bool = False,
) -> np.ndarray:
    """Assign Bemis-Murcko scaffold group IDs as a faster alternative to Butina."""
    scaffold_to_id: dict[str, int] = {}
    groups = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            key = f"__invalid_{i}"
        else:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol, includeChirality=include_chirality
            )
            key = scaf if scaf else f"__acyclic_{Chem.MolToSmiles(mol, canonical=True)}"
        if key not in scaffold_to_id:
            scaffold_to_id[key] = len(scaffold_to_id)
        groups.append(scaffold_to_id[key])
    return np.asarray(groups, dtype=int)


def get_butina_kfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    smiles_col: str = "SMILES",
    stratify_col: str | None = None,
    tanimoto_cutoff: float = 0.35,
    radius: int = 2,
    n_bits: int = 2048,
    random_state: int = 42,
    precomputed_groups: np.ndarray | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Create GroupKFold or StratifiedGroupKFold splits grouped by Butina clusters.

    Parameters
    ----------
    df : pd.DataFrame
        Training DataFrame containing ``smiles_col``.
    n_splits : int
        Number of CV folds.
    smiles_col : str
        Column name holding SMILES strings.
    stratify_col : str | None
        Optional discrete label column (e.g. ``"hERG_Tier"``) for
        ``StratifiedGroupKFold``. Rows with NaN in ``stratify_col`` are assigned
        a temporary ``-1`` stratum so all rows stay in the split.
    tanimoto_cutoff : float
        Tanimoto similarity threshold for Taylor-Butina clustering (default 0.35).
    radius : int
        Morgan fingerprint radius.
    n_bits : int
        Morgan fingerprint length.
    random_state : int
        Random seed used when ``StratifiedGroupKFold(shuffle=True)`` is selected.
    precomputed_groups : np.ndarray | None
        Reuse already computed cluster IDs to avoid recomputing pairwise Tanimoto.

    Returns
    -------
    splits : list[tuple[np.ndarray, np.ndarray]]
        List of ``(train_idx, val_idx)`` index arrays.
    groups : np.ndarray
        Cluster ID array of length ``len(df)``.
    """
    groups = (
        np.asarray(precomputed_groups)
        if precomputed_groups is not None
        else butina_cluster_ids(
            df[smiles_col].tolist(),
            radius=radius,
            n_bits=n_bits,
            tanimoto_cutoff=tanimoto_cutoff,
        )
    )

    dummy_x = np.zeros((len(df), 1), dtype=np.int8)
    if stratify_col is not None:
        y = df[stratify_col].fillna(-1).astype(int).to_numpy()
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        splits = list(splitter.split(dummy_x, y, groups=groups))
    else:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(dummy_x, groups=groups))

    return splits, groups
