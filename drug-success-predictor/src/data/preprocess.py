"""
Step 4 — Data Cleaning
======================
Downloads the ClinTox dataset from TDC, then:
  1. Removes duplicate SMILES
  2. Removes rows with missing SMILES or Target
  3. Validates SMILES (drops unparseable molecules)
  4. Saves clean dataset → data/processed/clean_dataset.csv

Run:
    python src/data/preprocess.py
"""

import os
import warnings
import pandas as pd
from rdkit import Chem

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
RAW_DIR       = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
RAW_PATH      = os.path.join(RAW_DIR, "drugs.csv")
CLEAN_PATH    = os.path.join(PROCESSED_DIR, "clean_dataset.csv")

SMILES_COL = "Drug"
TARGET_COL = "Y"


# --------------------------------------------------------------------------
# Step 1 — Download dataset (ClinTox via TDC)
# --------------------------------------------------------------------------

def download_clintox() -> pd.DataFrame:
    """Download ClinTox from TDC and save raw CSV."""
    from tdc.single_pred import Tox

    os.makedirs(RAW_DIR, exist_ok=True)
    print("Downloading ClinTox from TDC...")
    data  = Tox(name="ClinTox")
    split = data.get_split()
    df    = pd.concat([split["train"], split["valid"], split["test"]], ignore_index=True)
    df.to_csv(RAW_PATH, index=False)
    print(f"  Raw dataset saved → {RAW_PATH}  ({len(df)} rows)")
    return df


# --------------------------------------------------------------------------
# Step 2 — Remove duplicates
# --------------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=[SMILES_COL])
    after = len(df)
    print(f"  Duplicates removed: {before - after}  (rows remaining: {after})")
    return df


# --------------------------------------------------------------------------
# Step 3 — Remove missing values
# --------------------------------------------------------------------------

def remove_missing(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=[SMILES_COL, TARGET_COL])
    after = len(df)
    print(f"  Missing rows removed: {before - after}  (rows remaining: {after})")
    return df


# --------------------------------------------------------------------------
# Step 4 — Validate SMILES
# --------------------------------------------------------------------------

def validate_smiles(df: pd.DataFrame) -> pd.DataFrame:
    def is_valid(smi):
        try:
            return Chem.MolFromSmiles(smi) is not None
        except Exception:
            return False

    before = len(df)
    mask   = df[SMILES_COL].apply(is_valid)
    df     = df[mask].copy()
    after  = len(df)
    print(f"  Invalid SMILES removed: {before - after}  (rows remaining: {after})")
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Load (download if needed)
    if os.path.exists(RAW_PATH):
        print(f"Raw file found at {RAW_PATH}, loading...")
        df = pd.read_csv(RAW_PATH)
    else:
        df = download_clintox()

    print(f"\nStarting cleaning — initial rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}\n")

    df = remove_duplicates(df)
    df = remove_missing(df)
    df = validate_smiles(df)

    # Rename for clarity
    df = df.rename(columns={TARGET_COL: "label"})

    # Summary
    print(f"\nClean dataset — {len(df)} rows")
    print(f"  Positive (approved) : {(df['label'] == 1).sum()}")
    print(f"  Negative (failed)   : {(df['label'] == 0).sum()}")

    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved → {CLEAN_PATH}")


if __name__ == "__main__":
    main()
