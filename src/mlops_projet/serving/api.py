import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
import skops.io as sio
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlops_projet.features.build import build_features

DOSSIER = Path(os.environ.get("MODELE_DIR", "modele"))
TYPES_DE_CONFIANCE = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.tree._tree.Tree",
]
OuiNon = Literal["yes", "no"]


class Client(BaseModel):
    """Ce que l'API attend : un client, sans duration (fuite) ni y (la réponse)."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=18, le=100)
    job: Literal[
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ]
    marital: Literal["divorced", "married", "single"]
    education: Literal["primary", "secondary", "tertiary", "unknown"]
    default: OuiNon
    balance: int
    housing: OuiNon
    loan: OuiNon
    contact: Literal["cellular", "telephone", "unknown"]
    day: int = Field(ge=1, le=31)
    month: Literal[
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
    ]
    campaign: int = Field(ge=1)
    pdays: int = Field(ge=-1)
    previous: int = Field(ge=0)
    poutcome: Literal["failure", "other", "success", "unknown"]

    @model_validator(mode="after")
    def jamais_contacte_coherent(self):
        if (self.pdays == -1) != (self.previous == 0):
            raise ValueError("pdays vaut -1 si et seulement si previous vaut 0")
        return self


class Prediction(BaseModel):
    """Ce que l'API renvoie."""

    probabilite: float
    appeler: bool
    seuil: float
    version_modele: str


modele = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Au démarrage : charger le modèle UNE fois (pas à chaque requête)."""
    modele["pipeline"] = sio.load(DOSSIER / "model.skops", trusted=TYPES_DE_CONFIANCE)
    modele["info"] = json.loads((DOSSIER / "info.json").read_text())
    yield
    modele.clear()


app = FastAPI(title="Bank Marketing : qui appeler ?", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Le service répond-il, et quel modèle sert-il ?"""
    return {"statut": "ok", "version_modele": str(modele["info"]["version"])}


@app.post("/predict")
def predict(client: Client) -> Prediction:
    """Un client → sa probabilité de souscrire et la décision d'appeler."""
    X = build_features(pd.DataFrame([client.model_dump()]))
    proba = float(modele["pipeline"].predict_proba(X)[0, 1])
    seuil = modele["info"]["seuil"]
    return Prediction(
        probabilite=round(proba, 3),
        appeler=proba >= seuil,
        seuil=seuil,
        version_modele=str(modele["info"]["version"]),
    )
