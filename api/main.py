import json
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("artifacts/model.joblib")
SCALER_PATH = Path("artifacts/scaler.joblib")
CONFIG_PATH = Path("artifacts/config.json")

FEATURE_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SCALE_COLS = ["Time", "Amount"]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)
    state["scaler"] = joblib.load(SCALER_PATH)
    with open(CONFIG_PATH, "r") as f:
        state["threshold"] = json.load(f)["threshold"]
    yield
    state.clear()


app = FastAPI(title="Credit Card Fraud Detection API", lifespan=lifespan)


class Transaction(BaseModel):
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get("/health")
def health():
    return {"status": "ok", "threshold": state["threshold"]}


@app.post("/predict")
def predict(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])[FEATURE_ORDER]
    df[SCALE_COLS] = state["scaler"].transform(df[SCALE_COLS])

    prob = float(state["model"].predict_proba(df)[0, 1])
    is_fraud = prob >= state["threshold"]

    return {
        "fraud_probability": round(prob, 6),
        "threshold": state["threshold"],
        "is_fraud": is_fraud,
        "status": "FLAGGED_FRAUD" if is_fraud else "LEGITIMATE",
    }