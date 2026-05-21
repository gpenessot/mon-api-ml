import os
from pathlib import Path

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

load_dotenv()

API_KEY_SECRET = os.getenv("API_KEY_SECRET")

app = FastAPI(
    title="API Prédiction de Churn Client",
    description=(
        "API de Machine Learning pour prédire le risque de churn d'un client. "
        "Construite avec FastAPI et déployée sur Render.\n\n"
        "**Endpoints protégés** : fournir le header `X-API-Key` pour `/predict`."
    ),
    version="1.0.0",
    contact={"name": "Gaël Penessot", "url": "https://github.com/gpenessot"},
)


# ── Modèle ─────────────────────────────────────────────────────────────────────

def _load_model():
    model_path = Path("model.pkl")
    if model_path.exists():
        return joblib.load(model_path)
    # Fallback : modèle minimal si model.pkl absent (CI / cold start)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    dummy = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression()),
    ])
    dummy.fit([[1, 20, 1, 0], [72, 120, 4, 1]], [1, 0])
    return dummy


model = _load_model()


# ── Sécurité ───────────────────────────────────────────────────────────────────

_api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verifier_cle_api(x_api_key: str = Depends(_api_key_scheme)):
    if API_KEY_SECRET and (not x_api_key or x_api_key != API_KEY_SECRET):
        raise HTTPException(status_code=401, detail="Clé d'API invalide ou manquante.")
    return x_api_key


# ── Schémas Pydantic ───────────────────────────────────────────────────────────

class ChurnFeatures(BaseModel):
    tenure: float = Field(..., ge=1, le=72, description="Ancienneté du client en mois")
    monthly_charges: float = Field(..., ge=0, description="Facture mensuelle en €")
    num_products: int = Field(1, ge=1, le=10, description="Nombre de produits souscrits")
    has_support: int = Field(0, ge=0, le=1, description="Client avec support premium (0/1)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "tenure": 6,
                    "monthly_charges": 85.0,
                    "num_products": 1,
                    "has_support": 0,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., description="Probabilité de churn entre 0 et 1")
    churn_risk: str = Field(..., description="Niveau de risque : Faible / Modéré / Élevé")
    recommendation: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
def read_root():
    return {
        "message": "API Prédiction de Churn opérationnelle.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["Monitoring"])
def health_check():
    """Vérifie que l'API et le modèle sont opérationnels."""
    model_loaded = model is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prédiction"],
    dependencies=[Depends(verifier_cle_api)],
)
def predict(data: ChurnFeatures):
    """
    Prédit le risque de churn d'un client.

    Retourne la probabilité de churn et une recommandation d'action.
    """
    X = np.array([[data.tenure, data.monthly_charges, data.num_products, data.has_support]])
    proba = float(model.predict_proba(X)[0][1])

    if proba < 0.3:
        risk, recommendation = "Faible", "Aucune action urgente requise."
    elif proba < 0.6:
        risk = "Modéré"
        recommendation = "Contacter le client pour une offre de fidélisation."
    else:
        risk = "Élevé"
        recommendation = "Intervention prioritaire — risque de départ imminent."

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_risk=risk,
        recommendation=recommendation,
    )
