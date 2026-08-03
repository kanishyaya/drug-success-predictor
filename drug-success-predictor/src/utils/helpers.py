"""
Shared utility functions used across the pipeline.
"""

import os
import json
import joblib
import pandas as pd


def ensure_dirs(*dirs):
    """Create directories if they don't exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def save_json(obj: dict, path: str):
    """Save a dict as a JSON file."""
    ensure_dirs(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"Saved JSON → {path}")


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def save_model(model, path: str):
    ensure_dirs(os.path.dirname(path))
    joblib.dump(model, path)
    print(f"Saved model → {path}")


def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(path)


def label_distribution(df: pd.DataFrame, col: str = "label"):
    counts = df[col].value_counts()
    total  = len(df)
    print(f"\nLabel distribution ({total} total):")
    for label, cnt in counts.items():
        print(f"  {label}: {cnt}  ({cnt/total:.1%})")
