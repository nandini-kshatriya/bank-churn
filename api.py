"""Prediction API. Run with: uvicorn api:app"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import MODEL_FEATURES, MODEL_FILE
from explain import explain
from profit import break_even_risk

state = {}


@asynccontextmanager
async def lifespan(app):
    if MODEL_FILE.exists():
        state["model"] = joblib.load(MODEL_FILE)
    yield
    state.clear()


app = FastAPI(title="Bank churn API", lifespan=lifespan)


class Customer(BaseModel):
    """Gender is not accepted because the model does not use it."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "Geography": "Germany", "CreditScore": 650, "Age": 48, "Tenure": 3,
        "Balance": 120000, "NumOfProducts": 1, "HasCrCard": 1,
        "IsActiveMember": 0, "EstimatedSalary": 70000,
    }})

    Geography: Literal["France", "Germany", "Spain"]
    CreditScore: int = Field(ge=300, le=900)
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=50)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict(customer: Customer):
    if "model" not in state:
        raise HTTPException(503, "Model not found. Run python run_all.py first.")
    pipeline = state["model"]["pipeline"]
    row = pd.DataFrame([customer.model_dump()])[MODEL_FEATURES]
    risk = float(pipeline.predict_proba(row)[0, 1])
    values = explain(pipeline, row, row)[0]
    effects = pd.Series(values.values, index=values.feature_names)
    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(3)
    return {
        "churn_risk": round(risk, 3),
        "worth_contacting": risk >= break_even_risk(),
        "main_reasons": [
            {"factor": name, "effect": "raises risk" if v > 0 else "lowers risk"}
            for name, v in top.items()
        ],
    }
