"""
Step 8 — Evaluate Models
=========================
Loads the saved model and feature columns, re-loads the feature dataset,
and produces a full evaluation report with:
  • Accuracy, Precision, Recall, F1, ROC-AUC
  • Confusion Matrix plot
  • ROC Curve comparison plot  (all 3 models retrained for comparison)
  • Feature Importance plot

Outputs → outputs/

Run:
    python src/models/evaluate.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FEATURE_PATH = os.path.join("data", "processed", "feature_dataset.csv")
MODEL_PATH   = os.path.join("models", "model.pkl")
FEAT_PATH    = os.path.join("models", "feature_columns.pkl")
OUTPUTS_DIR  = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

DESC_COLS = [
    "MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "NumAromaticRings", "NumRings",
    "NumHeavyAtoms", "FractionCSP3", "NumAliphaticRings", "MolMR",
]

COLORS = {
    "Logistic Regression": "#378ADD",
    "Random Forest":       "#1D9E75",
    "XGBoost":             "#7F77DD",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def load_data():
    df      = pd.read_csv(FEATURE_PATH)
    fp_cols = [c for c in df.columns if c.startswith("fp_")]
    feat    = DESC_COLS + fp_cols
    X = df[feat].values.astype(np.float32)
    y = df["label"].values.astype(int)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42), feat


def quick_train(X_train, y_train):
    """Re-train all three models for side-by-side evaluation."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {}

    lr = Pipeline([("sc", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    GridSearchCV(lr, {"clf__C": [0.01, 0.1, 1, 10]}, cv=cv,
                 scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
    # Use simple fit for speed during eval
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    sp = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         scale_pos_weight=sp, eval_metric="logloss",
                         random_state=42, n_jobs=-1)
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

    return models


def compute_metrics(name, model, X_test, y_test) -> dict:
    yp   = model.predict(X_test)
    ypr  = model.predict_proba(X_test)[:, 1]
    return {
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_test, yp),                  4),
        "Precision": round(precision_score(y_test, yp, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, yp,    zero_division=0), 4),
        "F1":        round(f1_score(y_test, yp,         zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_test, ypr),                  4),
    }


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_roc(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        ypr       = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, ypr)
        auc       = roc_auc_score(y_test, ypr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})",
                color=COLORS[name], lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — All Models")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "roc_curve.png")
    fig.savefig(path, dpi=150); plt.close()
    print(f"  Saved ROC curve → {path}")


def plot_confusion(model, X_test, y_test, model_name="Best Model"):
    yp = model.predict(X_test)
    cm = confusion_matrix(y_test, yp)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted 0", "Predicted 1"],
                yticklabels=["Actual 0",    "Actual 1"], ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    fig.savefig(path, dpi=150); plt.close()
    print(f"  Saved confusion matrix → {path}")


def plot_feature_importance(model, feature_cols, top_n=20):
    imp  = model.feature_importances_
    idx  = np.argsort(imp)[::-1][:top_n]
    names = [feature_cols[i] for i in idx]
    vals  = imp[idx]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(names[::-1], vals[::-1], color="#7F77DD")
    ax.set_xlabel("Feature importance")
    ax.set_title(f"Top {top_n} Features — XGBoost")
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
    fig.savefig(path, dpi=150); plt.close()
    print(f"  Saved feature importance → {path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    (X_train, X_test, y_train, y_test), feature_cols = load_data()

    print("Training models for evaluation...")
    models = quick_train(X_train, y_train)

    rows = [compute_metrics(n, m, X_test, y_test) for n, m in models.items()]
    df   = pd.DataFrame(rows).set_index("Model")

    print("\n── Evaluation Results ────────────────────────────────")
    print(df.to_string())

    best_name = df["ROC-AUC"].idxmax()
    print(f"\nBest model: {best_name}  (ROC-AUC={df.loc[best_name,'ROC-AUC']})")

    # Classification report
    yp = models[best_name].predict(X_test)
    print(f"\n── Classification Report ({best_name}) ──")
    print(classification_report(y_test, yp, target_names=["Failed", "Approved"]))

    print("\nGenerating plots...")
    plot_roc(models, X_test, y_test)
    plot_confusion(models[best_name], X_test, y_test, best_name)
    plot_feature_importance(models["XGBoost"], feature_cols)

    # Save updated report
    out = os.path.join(OUTPUTS_DIR, "performance_report.csv")
    df.to_csv(out)
    print(f"\nFull report saved → {out}")


if __name__ == "__main__":
    main()
