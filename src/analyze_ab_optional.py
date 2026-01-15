import os
import pandas as pd
import numpy as np

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from scipy.stats import chi2_contingency


LOG_PATH = os.getenv("AB_LOG_PATH", "./logs/ab_requests.csv")


def metrics_for_group(df: pd.DataFrame) -> dict:
    y = df["y_true"].astype(int).values
    y_pred = df["prediction_label"].astype(int).values

    out = {
        "n": len(df),
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }

    if "prediction_proba" in df.columns and df["prediction_proba"].notna().any():
        proba = df["prediction_proba"].astype(float).values
        out["roc_auc"] = float(roc_auc_score(y, proba))

    return out


def main():
    df = pd.read_csv(LOG_PATH)
    df = df.dropna(subset=["y_true", "prediction_label"])
    df["y_true"] = df["y_true"].astype(int)

    A = df[df["variant"] == "A"].copy()
    B = df[df["variant"] == "B"].copy()

    print("=== METRICS A (Production) ===")
    print(metrics_for_group(A))
    print("\n=== METRICS B (Staging) ===")
    print(metrics_for_group(B))

    A_correct = (A["y_true"].astype(int) == A["prediction_label"].astype(int)).sum()
    B_correct = (B["y_true"].astype(int) == B["prediction_label"].astype(int)).sum()

    cont = np.array([
        [A_correct, len(A) - A_correct],
        [B_correct, len(B) - B_correct],
    ])

    chi2, p_value, _, _ = chi2_contingency(cont)

    print("\n=== Chi-square for accuracy (correct vs incorrect) ===")
    print("contingency =", cont.tolist())
    print("p_value =", float(p_value))

    print("\nDecision example:")
    print("- if p_value < 0.05 and B_accuracy >= A_accuracy -> promote B to Production")


if __name__ == "__main__":
    main()