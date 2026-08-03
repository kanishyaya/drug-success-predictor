"""
Step 10 — Prediction Script
============================
SMILES → descriptors → model → result

Usage:
    python src/models/predict.py "CC(=O)Oc1ccccc1C(=O)O"
    python src/models/predict.py "CCO" "CC(=O)Nc1ccc(O)cc1"
"""

import sys
import os
import joblib
import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem

RDLogger.DisableLog('rdApp.*')  # suppress deprecation warnings

MODEL_PATH  = os.path.join("models", "model.pkl")
THRESH_PATH = os.path.join("models", "threshold.pkl")
N_FP_BITS   = 2048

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


def featurize(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    desc = [fn(mol) for fn in DESCRIPTOR_FUNCTIONS.values()]
    fp   = list(AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=N_FP_BITS))
    return np.array(desc + fp, dtype=np.float32).reshape(1, -1)


def predict(smiles_list: list[str]):
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at '{MODEL_PATH}'.")
        print("  Run: python src/models/train.py  first.")
        sys.exit(1)

    model     = joblib.load(MODEL_PATH)
    threshold = joblib.load(THRESH_PATH) if os.path.exists(THRESH_PATH) else 0.5
    print(f"Loaded model  → {MODEL_PATH}")
    print(f"Threshold     → {threshold:.3f}\n")
    print("=" * 60)

    for smi in smiles_list:
        X = featurize(smi)
        if X is None:
            print(f"SMILES      : {smi}")
            print("Result      : INVALID SMILES — could not parse")
            print("-" * 60)
            continue

        prob    = model.predict_proba(X)[0][1]
        outcome = "✅  LIKELY TO SUCCEED" if prob >= threshold else "❌  LIKELY TO FAIL"
        filled  = int(prob * 30)
        bar     = "█" * filled + "░" * (30 - filled)

        print(f"SMILES      : {smi}")
        print(f"Prediction  : {outcome}")
        print(f"Probability : {prob:.1%}")
        print(f"Score       : [{bar}] {prob:.3f}")
        print(f"Threshold   : {threshold:.3f}")
        print("-" * 60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    predict(sys.argv[1:])
