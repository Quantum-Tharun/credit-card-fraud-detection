from pathlib import Path
import joblib
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.preprocess import load_and_split_data

MODEL_PATH = Path("artifacts/model.joblib")


def evaluate_model(name, model, X_test, y_test):
    y_probs = model.predict_proba(X_test)[:, 1]
    y_preds = (y_probs >= 0.5).astype(int)

    pr_auc = average_precision_score(y_test, y_probs)
    precision = precision_score(y_test, y_preds, zero_division=0)
    recall = recall_score(y_test, y_preds, zero_division=0)
    f1 = f1_score(y_test, y_preds, zero_division=0)

    print(f"\n--- {name} ---")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    return pr_auc


def train_and_compare():
    X_train, X_test, y_train, y_test = load_and_split_data()

    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count

    models = {}

    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    models["Logistic Regression (Balanced)"] = lr

    xgb_weighted = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    xgb_weighted.fit(X_train, y_train)
    models["XGBoost (scale_pos_weight)"] = xgb_weighted

    smote = SMOTE(sampling_strategy=0.2, random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

    xgb_smote = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    xgb_smote.fit(X_train_smote, y_train_smote)
    models["XGBoost (SMOTE)"] = xgb_smote

    best_name = None
    best_model = None
    best_score = -1.0

    for name, model in models.items():
        score = evaluate_model(name, model, X_test, y_test)
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\nSaved winner: {best_name} (PR-AUC: {best_score:.4f}) -> {MODEL_PATH}")


if __name__ == "__main__":
    train_and_compare()