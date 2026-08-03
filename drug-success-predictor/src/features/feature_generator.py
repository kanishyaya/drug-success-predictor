"""
Step 5 — Feature Generation
============================
Converts each SMILES string into a numeric feature vector using:
  • 12 RDKit molecular descriptors
  • 2048-bit ECFP4 Morgan fingerprints
  • Lipinski Rule-of-Five flag

Input  : data/processed/clean_dataset.csv
Output : data/processed/feature_dataset.csv

Run:
    python src/features/feature_generator.py
"""

import os
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
CLEAN_PATH   = os.path.join("data", "processed", "clean_dataset.csv")
FEATURE_PATH = os.path.join("data", "processed", "feature_dataset.csv")
SMILES_COL   = "Drug"
N_FP_BITS    = 2048


# --------------------------------------------------------------------------
# Descriptor definitions
# --------------------------------------------------------------------------
DESCRIPTOR_FUNCTIONS = {
    "MolWt":             Descriptors.MolWt,
    "LogP":              Descriptors.MolLogP,
    "TPSA":              Descriptors.TPSA,
    "NumHDonors":        rdMolDescriptors.CalcNumHBD,
    "NumHAcceptors":     rdMolDescriptors.CalcNumHBA,
    "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds,
    "NumAromaticRings":  rdMolDescriptors.CalcNumAromaticRings,
    "NumRings":          rdMolDescriptors.CalcNumRings,
    "NumHeavyAtoms":     Descriptors.HeavyAtomCount,
    "FractionCSP3":      rdMolDescriptors.CalcFractionCSP3,
    "NumAliphaticRings": rdMolDescriptors.CalcNumAliphaticRings,
    "MolMR":             Descriptors.MolMR,
}


# --------------------------------------------------------------------------
# Per-molecule feature extraction
# --------------------------------------------------------------------------

def smiles_to_descriptors(smiles: str) -> dict | None:
    """Return dict of RDKit descriptors, or None if SMILES is invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return {name: fn(mol) for name, fn in DESCRIPTOR_FUNCTIONS.items()}


def smiles_to_ecfp4(smiles: str, n_bits: int = N_FP_BITS) -> np.ndarray | None:
    """Return ECFP4 fingerprint as numpy array, or None if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    return np.array(fp)


def lipinski_ro5(row: pd.Series) -> bool:
    """True if molecule passes Lipinski's Rule of Five."""
    return (
        row["MolWt"]         <= 500 and
        row["LogP"]          <=   5 and
        row["NumHDonors"]    <=   5 and
        row["NumHAcceptors"] <=  10
    )


# --------------------------------------------------------------------------
# Build full feature matrix
# --------------------------------------------------------------------------

def build_features(df: pd.DataFrame, smiles_col: str = SMILES_COL) -> pd.DataFrame:
    """
    For every row in df, compute descriptors + fingerprints.
    Drops rows where SMILES cannot be parsed.

    Example
    -------
    Input SMILES : CCO
    Output vector: [46.07, -0.18, 20.23, 1, 1, 0, 0, 0, 3, 1.0, 0, 15.54, 0, fp_0...fp_2047]
    """
    print(f"\nGenerating features for {len(df)} molecules...")

    desc_rows = []
    fp_rows   = []
    valid_idx = []

    for idx, row in tqdm(df.iterrows(), total=len(df)):
        smi  = row[smiles_col]
        desc = smiles_to_descriptors(smi)
        fp   = smiles_to_ecfp4(smi)
        if desc is None or fp is None:
            continue
        desc_rows.append(desc)
        fp_rows.append(fp)
        valid_idx.append(idx)

    print(f"  Valid: {len(valid_idx)} / {len(df)}")

    desc_df = pd.DataFrame(desc_rows, index=valid_idx)
    fp_df   = pd.DataFrame(
        fp_rows,
        index=valid_idx,
        columns=[f"fp_{i}" for i in range(N_FP_BITS)],
    )

    out = df.loc[valid_idx].copy()
    out = pd.concat([out, desc_df, fp_df], axis=1)
    out["Lipinski_Ro5"] = out.apply(lipinski_ro5, axis=1)

    print(f"  Feature matrix shape: {out.shape}")
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    if not os.path.exists(CLEAN_PATH):
        raise FileNotFoundError(
            f"{CLEAN_PATH} not found. Run src/data/preprocess.py first."
        )

    df     = pd.read_csv(CLEAN_PATH)
    feat   = build_features(df, smiles_col=SMILES_COL)
    feat.to_csv(FEATURE_PATH, index=False)
    print(f"\nSaved feature dataset → {FEATURE_PATH}")

    # Quick preview
    desc_cols = list(DESCRIPTOR_FUNCTIONS.keys()) + ["Lipinski_Ro5"]
    print("\nSample descriptors (first 3 rows):")
    print(feat[desc_cols].head(3).to_string())


if __name__ == "__main__":
    main()
