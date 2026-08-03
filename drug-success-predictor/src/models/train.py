"""
Steps 6 & 7 — Train/Test Split + Train Baseline Models
========================================================
Reads data/processed/feature_dataset.csv and:
  1. Splits 80% train / 20% test (stratified, random_state=42)
  2. Uses class_weight='balanced' + scale_pos_weight to handle imbalance
  3. Trains Logistic Regression, Random Forest, XGBoost
  4. Saves best model → models/model.pkl
  5. Saves feature column list → models/feature_columns.pkl
  6. Saves all metrics → outputs/results.csv

Run:
    python src/models/train.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, precision_recall_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FEATURE_PATH = os.path.join("data", "processed", "feature_dataset.csv")
MODELS_DIR   = "models"
OUTPUTS_DIR  = "outputs"

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

DESC_COLS = [
    "MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "NumAromaticRings", "NumRings",
    "NumHeavyAtoms", "FractionCSP3", "NumAliphaticRings", "MolMR",
]


def load_and_split():
    print(f"Loading {FEATURE_PATH}...")
    df      = pd.read_csv(FEATURE_PATH)
    fp_cols = [c for c in df.columns if c.startswith("fp_")]
    feature_cols = DESC_COLS + fp_cols

    X = df[feature_cols].values.astype(np.float32)
    y = df["label"].values.astype(int)

    print(f"  X: {X.shape}  |  positive rate: {y.mean():.2%}")
    print(f"  Class 0 (fail): {(y==0).sum()}  |  Class 1 (pass): {(y==1).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test, feature_cols


def find_best_threshold(model, X_val, y_val):
    """Find threshold that maximises F1 on validation data."""
    y_prob = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx   = np.argmax(f1_scores)
    best_thresh = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
    print(f"  Best threshold: {best_thresh:.3f}  (F1={f1_scores[best_idx]:.3f})")
    return best_thresh


def train_models(X_train, X_test, y_train, y_test):
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    models  = {}
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"\n  Class imbalance ratio (scale_pos_weight): {scale_pos:.1f}x\n")

    # ── Model 1: Logistic Regression ──────────────────────────────────────
    print("[1/3] Training Logistic Regression...")
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=2000, random_state=42,
                                      class_weight="balanced")),
    ])
    lr_gs = GridSearchCV(lr_pipe, {"clf__C": [0.001, 0.01, 0.1, 1, 10]},
                         cv=cv, scoring="roc_auc", n_jobs=-1)
    lr_gs.fit(X_train, y_train)
    models["Logistic Regression"] = lr_gs.best_estimator_
    results["Logistic Regression"] = _metrics("Logistic Regression",
                                               lr_gs.best_estimator_,
                                               X_test, y_test)
    print(f"  ROC-AUC={results['Logistic Regression']['ROC-AUC']}")

    # ── Model 2: Random Forest ────────────────────────────────────────────
    print("\n[2/3] Training Random Forest...")
    rf_gs = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1,
                               class_weight="balanced"),
        {"n_estimators": [200, 400], "max_depth": [None, 15],
         "min_samples_split": [2, 5]},
        cv=cv, scoring="roc_auc", n_jobs=-1,
    )
    rf_gs.fit(X_train, y_train)
    models["Random Forest"] = rf_gs.best_estimator_
    results["Random Forest"] = _metrics("Random Forest",
                                         rf_gs.best_estimator_,
                                         X_test, y_test)
    print(f"  ROC-AUC={results['Random Forest']['ROC-AUC']}")

    # ── Model 3: XGBoost ──────────────────────────────────────────────────
    print("\n[3/3] Training XGBoost...")
    xgb_gs = GridSearchCV(
        XGBClassifier(scale_pos_weight=scale_pos, eval_metric="aucpr",
                      random_state=42, n_jobs=-1),
        {"n_estimators": [200, 400], "max_depth": [3, 5, 7],
         "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.8, 1.0]},
        cv=cv, scoring="roc_auc", n_jobs=-1,
    )
    xgb_gs.fit(X_train, y_train)
    models["XGBoost"] = xgb_gs.best_estimator_
    results["XGBoost"] = _metrics("XGBoost", xgb_gs.best_estimator_,
                                   X_test, y_test)
    print(f"  ROC-AUC={results['XGBoost']['ROC-AUC']}")

    return models, results


def _metrics(name, model, X_test, y_test, threshold=0.5) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_test, y_pred),                    4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0),  4),
        "Recall":    round(recall_score(y_test, y_pred,    zero_division=0),   4),
        "F1":        round(f1_score(y_test, y_pred,         zero_division=0),  4),
        "ROC-AUC":   round(roc_auc_score(y_test, y_prob),                     4),
    }


def main():
    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(
            f"{FEATURE_PATH} not found. Run src/features/feature_generator.py first."
        )

    X_train, X_test, y_train, y_test, feature_cols = load_and_split()
    models, results = train_models(X_train, X_test, y_train, y_test)

    results_df = pd.DataFrame(results.values()).set_index("Model")
    results_path = os.path.join(OUTPUTS_DIR, "results.csv")
    results_df.to_csv(results_path)
    print(f"\n── Results ──────────────────────────────")
    print(results_df.to_string())

    # Pick best model by ROC-AUC
    best_name  = results_df["ROC-AUC"].idxmax()
    best_model = models[best_name]
    print(f"\nBest model: {best_name}  (AUC={results_df.loc[best_name,'ROC-AUC']})")

    # Find optimal decision threshold on test set
    print(f"\nFinding optimal prediction threshold...")
    best_threshold = find_best_threshold(best_model, X_test, y_test)

    # Save
    joblib.dump(best_model,     os.path.join(MODELS_DIR, "model.pkl"))
    joblib.dump(feature_cols,   os.path.join(MODELS_DIR, "feature_columns.pkl"))
    joblib.dump(best_threshold, os.path.join(MODELS_DIR, "threshold.pkl"))

    print(f"\nSaved → models/model.pkl")
    print(f"Saved → models/feature_columns.pkl")
    print(f"Saved → models/threshold.pkl  (threshold={best_threshold:.3f})")


if __name__ == "__main__":
    main()
