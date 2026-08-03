# Drug Success Predictor

An end-to-end machine learning pipeline to predict whether a drug candidate
will succeed in clinical trials, using molecular descriptors and fingerprints
computed with RDKit, trained on the ClinTox dataset from TDC.

---

## Project Structure

```
drug-success-predictor/
├── data/
│   ├── raw/                    # Original downloaded dataset (drugs.csv)
│   └── processed/              # Cleaned and featurized CSVs
├── models/                     # Saved model files (.pkl)
├── notebooks/                  # EDA and exploration notebooks
├── outputs/                    # Plots and performance reports
├── src/
│   ├── data/
│   │   └── preprocess.py       # Step 4 — Data cleaning
│   ├── features/
│   │   └── feature_generator.py# Step 5 — Molecular feature engineering
│   ├── models/
│   │   ├── train.py            # Step 6 & 7 — Split + Train models
│   │   ├── evaluate.py         # Step 8 — Evaluate and compare models
│   │   └── predict.py          # Step 10 — Predict on new SMILES
│   └── utils/
│       └── helpers.py          # Shared utility functions
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download & Clean Data (Steps 2–4)

```bash
python src/data/preprocess.py
```

Downloads ClinTox from TDC, validates SMILES, removes duplicates/nulls,
and saves `data/processed/clean_dataset.csv`.

### 3. Generate Features (Step 5)

```bash
python src/features/feature_generator.py
```

Converts each molecule to RDKit descriptors + ECFP4 fingerprints.
Saves `data/processed/feature_dataset.csv`.

### 4. Train Models (Steps 6–7)

```bash
python src/models/train.py
```

Runs 80/20 split, trains Logistic Regression, Random Forest, and XGBoost
with cross-validated hyperparameter search.

### 5. Evaluate (Step 8)

```bash
python src/models/evaluate.py
```

Prints metrics table, generates ROC curve, confusion matrix, and feature
importance plots in `outputs/`.

### 6. Predict (Step 10)

```bash
python src/models/predict.py "CC(=O)Oc1ccccc1C(=O)O"
python src/models/predict.py "CCO" "CCC" "CN1CCC[C@H]1c2cccnc2"
```

---

## Models Trained

| Model               | Notes                              |
|---------------------|------------------------------------|
| Logistic Regression | Baseline; fast, interpretable      |
| Random Forest       | Ensemble; handles non-linearity    |
| XGBoost             | Gradient boosting; typically best  |

---

## Dataset

- **ClinTox** via [TDC](https://tdcommons.ai/)
- Label `1` = FDA Approved, `0` = Failed clinical trials
- ~1,400 molecules

---

## Outputs

| File                              | Description                     |
|-----------------------------------|---------------------------------|
| `data/processed/clean_dataset.csv`| Cleaned SMILES + labels         |
| `data/processed/feature_dataset.csv` | ML-ready feature matrix      |
| `models/model.pkl`                | Best trained model              |
| `models/feature_columns.pkl`      | Feature column names            |
| `outputs/performance_report.csv`  | Metrics for all 3 models        |
| `outputs/roc_curve.png`           | ROC curves comparison           |
| `outputs/confusion_matrix.png`    | Confusion matrix (best model)   |
| `outputs/feature_importance.png`  | Top-20 XGBoost features         |
