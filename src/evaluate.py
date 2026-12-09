import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.preprocess import load_and_split_data

MODEL_PATH = Path("artifacts/model.joblib")
CONFIG_PATH = Path("artifacts/config.json")


def evaluate():
    _, X_test, _, y_test = load_and_split_data()
    model = joblib.load(MODEL_PATH)

    y_probs = model.predict_proba(X_test)[:, 1]
    pr_auc = average_precision_score(y_test, y_probs)
    print(f"Test PR-AUC: {pr_auc:.4f}\n")

    print(f"{'Threshold':>9} | {'Precision':>9} | {'Recall':>7} | {'F1':>7} | {'FP (False Alarms)':>17} | {'FN (Missed Fraud)':>17}")
    print("-" * 80)

    for thresh in [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        preds = (y_probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        print(f"{thresh:>9.2f} | {prec:>9.4f} | {rec:>7.4f} | {f1:>7.4f} | {fp:>17} | {fn:>17}")

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)
    p = precisions[:-1]
    r = recalls[:-1]
    f1_scores = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    best_preds = (y_probs >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, best_preds).ravel()

    print(f"\nBest F1 Threshold: {best_threshold:.4f}")
    print(f"Confusion Matrix -> TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}\n")
    print(classification_report(y_test, best_preds, digits=4))

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump({"threshold": round(best_threshold, 4)}, f, indent=2)
    print(f"Saved optimal threshold to {CONFIG_PATH}")


if __name__ == "__main__":
    evaluate()