# Credit Card Fraud Detection System

An end-to-end machine learning pipeline and real-time FastAPI inference service that detects fraudulent credit card transactions under extreme class imbalance (`0.172%` fraud rate). Built with leak-free preprocessing, gradient boosted trees (XGBoost), Precision-Recall threshold calibration, and startup-cached model serving.

## System Architecture

```text
data/creditcard.csv (284,807 raw transactions)
       │
       ▼
src/preprocess.py  ──► artifacts/scaler.joblib
  • Deduplication (1,081 duplicate rows removed)
  • Stratified 80/20 split (preserves 0.17% fraud ratio)
  • RobustScaler fit strictly on X_train["Time", "Amount"]
       │
       ▼
src/train.py       ──► artifacts/model.joblib
  • Benchmarks Logistic Regression vs. XGBoost (scale_pos_weight) vs. XGBoost (SMOTE)
  • Selects and persists best model by Test PR-AUC
       │
       ▼
src/evaluate.py    ──► artifacts/config.json
  • Precision-Recall curve & confusion matrix analysis
  • Calibrates optimal decision threshold (0.8598)
       │
       ▼
api/main.py        ──► FastAPI (GET /health, POST /predict)
  • Loads model, scaler, and threshold once at startup via lifespan
  • Validates incoming payloads with Pydantic and scores in real time
