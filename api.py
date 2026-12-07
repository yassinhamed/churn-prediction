import json
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

APP_VERSION = (os.getenv("RENDER_GIT_COMMIT") or os.getenv("APP_VERSION", "dev"))[:7]

# Artefacts produits par le TP3 puis par retrain.py
model = joblib.load("model.joblib")
expected_columns = list(joblib.load("expected_columns.joblib"))

with open("best_run.json", encoding="utf-8") as f:
    best_run = json.load(f)

with open("feature_schema.json", encoding="utf-8") as f:
    FEATURE_SCHEMA = json.load(f)

# Origines autorisées à appeler l'API depuis un navigateur
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "https://TON-USERNAME.github.io,http://localhost:5500",
).split(",")

app = FastAPI(title="Churn Prediction API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in ALLOWED_ORIGINS if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "modele": best_run["run_name"],
        "f1": best_run["f1"],
        "entraine_le": best_run.get("trained_at"),
    }


@app.get("/schema")
def schema():
    return FEATURE_SCHEMA


@app.post("/predict")
def predict(client: dict):
    missing = [f["name"] for f in FEATURE_SCHEMA["fields"] if f["name"] not in client]
    if missing:
        raise HTTPException(status_code=422, detail=f"Champs manquants: {missing}")

    try:
        row = pd.get_dummies(pd.DataFrame([client]))
        row = row.reindex(columns=expected_columns, fill_value=0).astype(float)
        proba = float(model.predict_proba(row)[0][1])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Entrée invalide: {exc}")

    return {"churn": int(proba >= 0.5), "probabilite": round(proba, 4)}