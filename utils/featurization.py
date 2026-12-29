"""Molecular standardization, fingerprints, and 2D RDKit descriptors."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, MACCSkeys
from rdkit.Chem.MolStandardize import rdMolStandardize

# Compact set of ADMET-relevant 2D physicochemical descriptors, including
# polarity, charge, and hydrogen-bonding features important for Gram-negative
# antibacterial chemical space.
ADMET_DESCRIPTOR_NAMES: tuple[str, ...] = (
    "MolWt",
    "ExactMolWt",
    "HeavyAtomCount",
    "MolLogP",
    "MolMR",
    "TPSA",
    "LabuteASA",
    "NumHDonors",
    "NumHAcceptors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "NumAliphaticRings",
    "NumSaturatedRings",
    "FractionCSP3",
    "qed",
    "NOCount",
    "NHOHCount",
    "BertzCT",
    "BalabanJ",
    "HallKierAlpha",
    "Kappa1",
    "Kappa2",
    "Kappa3",
    "Chi0v",
    "Chi1v",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge",
)


def standardize_smiles(
    smiles: str,
    largest_fragment_only: bool = True,
    uncharge: bool = False,
) -> str | None:
    """Canonicalize a SMILES string, optionally stripping salts and uncharging.

    Returns ``None`` if RDKit cannot parse the input SMILES.
    """
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    if largest_fragment_only:
        chooser = rdMolStandardize.LargestFragmentChooser()
        mol = chooser.choose(mol)
    if uncharge:
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def _parse_mols(smiles_list: Iterable[str]) -> list[Chem.Mol | None]:
    return [Chem.MolFromSmiles(str(s)) for s in smiles_list]


def compute_morgan_fingerprints(
    smiles_list: Iterable[str],
    radius: int = 2,
    n_bits: int = 2048,
    use_counts: bool = False,
    use_chirality: bool = True,
) -> np.ndarray:
    """Compute Morgan (ECFP) fingerprints as a 2D float32 numpy array."""
    mols = _parse_mols(smiles_list)
    arr = np.zeros((len(mols), n_bits), dtype=np.float32)

    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=n_bits,
            includeChirality=use_chirality,
        )
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            if use_counts:
                arr[i] = gen.GetCountFingerprintAsNumPy(mol)
            else:
                arr[i] = gen.GetFingerprintAsNumPy(mol)
    except ImportError:
        for i, mol in enumerate(mols):
            if mol is None:
                continue
            if use_counts:
                fp = AllChem.GetHashedMorganFingerprint(
                    mol, radius, nBits=n_bits, useChirality=use_chirality
                )
                for bit, count in fp.GetNonzeroElements().items():
                    arr[i, bit] = float(count)
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(
                    mol, radius, nBits=n_bits, useChirality=use_chirality
                )
                arr[i] = np.asarray(fp, dtype=np.float32)

    return arr


def compute_maccs_keys(smiles_list: Iterable[str]) -> np.ndarray:
    """Compute 167-bit MACCS structural keys as a 2D float32 numpy array."""
    mols = _parse_mols(smiles_list)
    arr = np.zeros((len(mols), 167), dtype=np.float32)
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        fp = MACCSkeys.GenMACCSKeys(mol)
        arr[i] = np.asarray(fp, dtype=np.float32)
    return arr


def compute_rdkit_descriptors(
    smiles_list: Iterable[str],
    descriptor_names: Iterable[str] | None = ADMET_DESCRIPTOR_NAMES,
    include_formal_charge: bool = True,
) -> pd.DataFrame:
    """Compute 2D RDKit physicochemical descriptors with NaN/inf sanitization.

    Parameters
    ----------
    smiles_list : Iterable[str]
        Input SMILES strings.
    descriptor_names : Iterable[str] | None
        Descriptor names from ``rdkit.Chem.Descriptors.descList``. If ``None``,
        computes all available 2D RDKit descriptors.
    include_formal_charge : bool
        If True, appends ``FormalCharge`` and ``AbsFormalCharge`` columns.
    """
    desc_map = dict(Descriptors.descList)
    if descriptor_names is None:
        selected = list(desc_map.items())
    else:
        missing = [name for name in descriptor_names if name not in desc_map]
        if missing:
            raise ValueError(f"Unknown RDKit descriptor(s): {missing}")
        selected = [(name, desc_map[name]) for name in descriptor_names]

    mols = _parse_mols(smiles_list)
    rows = []
    for mol in mols:
        row: dict[str, float] = {}
        if mol is None:
            for name, _ in selected:
                row[name] = np.nan
            if include_formal_charge:
                row["FormalCharge"] = np.nan
                row["AbsFormalCharge"] = np.nan
        else:
            for name, func in selected:
                try:
                    val = float(func(mol))
                except Exception:
                    val = np.nan
                row[name] = val if np.isfinite(val) else np.nan
            if include_formal_charge:
                fc = float(Chem.GetFormalCharge(mol))
                row["FormalCharge"] = fc
                row["AbsFormalCharge"] = abs(fc)
        rows.append(row)

    df = pd.DataFrame(rows, dtype=np.float32)
    return df.replace([np.inf, -np.inf], np.nan)


def build_feature_matrix(
    smiles_list: Iterable[str],
    morgan_radius: int = 2,
    morgan_bits: int = 2048,
    use_counts: bool = True,
    include_maccs: bool = True,
    include_descriptors: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Build a combined feature matrix (Morgan + MACCS + ADMET descriptors).

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape ``(n_samples, n_features)`` (float32).
    feature_names : list[str]
        Corresponding column names.
    """
    smiles = list(smiles_list)
    blocks: list[np.ndarray] = []
    names: list[str] = []

    if morgan_bits > 0:
        fp = compute_morgan_fingerprints(
            smiles, radius=morgan_radius, n_bits=morgan_bits, use_counts=use_counts
        )
        blocks.append(fp)
        prefix = f"ecfp{morgan_radius * 2}_{'cnt' if use_counts else 'bit'}"
        names.extend(f"{prefix}_{i}" for i in range(morgan_bits))

    if include_maccs:
        maccs = compute_maccs_keys(smiles)
        blocks.append(maccs)
        names.extend(f"maccs_{i}" for i in range(maccs.shape[1]))

    if include_descriptors:
        desc_df = compute_rdkit_descriptors(smiles)
        blocks.append(desc_df.to_numpy(dtype=np.float32))
        names.extend(desc_df.columns.tolist())

    if not blocks:
        raise ValueError("At least one feature block must be enabled.")

    return np.hstack(blocks), names
