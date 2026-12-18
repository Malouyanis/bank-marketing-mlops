import json

import pytest
import skops.io as sio
from fastapi.testclient import TestClient

from mlops_projet.models.pipeline import build_pipeline
from mlops_projet.serving import api

CLIENT = {
    "age": 58,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 2143,
    "housing": "yes",
    "loan": "no",
    "contact": "unknown",
    "day": 5,
    "month": "may",
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


@pytest.fixture(scope="module")
def client(jeu, tmp_path_factory):
    """Un petit modèle appris sur l'échantillon : pas besoin du registre ni de data/."""
    dossier = tmp_path_factory.mktemp("modele")
    X, y = jeu
    sio.dump(build_pipeline("hgb").fit(X, y), dossier / "model.skops")
    (dossier / "info.json").write_text(json.dumps({"version": "test", "seuil": 0.1}))
    api.DOSSIER = dossier
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"statut": "ok", "version_modele": "test"}


def test_predict(client):
    reponse = client.post("/predict", json=CLIENT)
    assert reponse.status_code == 200
    resultat = reponse.json()
    assert 0 <= resultat["probabilite"] <= 1
    assert resultat["appeler"] == (resultat["probabilite"] >= resultat["seuil"])


def test_metier_inconnu_refuse(client):
    reponse = client.post("/predict", json={**CLIENT, "job": "pilote"})
    assert reponse.status_code == 422


def test_champ_manquant_refuse(client):
    incomplet = {k: v for k, v in CLIENT.items() if k != "age"}
    assert client.post("/predict", json=incomplet).status_code == 422


def test_regle_entre_colonnes(client):
    incoherent = {**CLIENT, "previous": 3}
    assert client.post("/predict", json=incoherent).status_code == 422


def test_champ_en_trop_refuse(client):
    assert client.post("/predict", json={**CLIENT, "duration": 261}).status_code == 422
