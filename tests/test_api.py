import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main, monitoring
from src.train_v110 import OUT, ROOT, prepare

FULL = {"Neighborhood": "NAmes", "MS Zoning": "RL", "Bldg Type": "1Fam", "House Style": "1Story",
        "Kitchen Qual": "TA", "Overall Qual": 6, "Overall Cond": 5, "Year Built": 2000,
        "Gr Liv Area": 1600, "Lot Area": 9000, "Total Bsmt SF": 900, "Garage Cars": 2,
        "Garage Area": 450, "Full Bath": 2, "Bedroom AbvGr": 3}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(monitoring, "LOG_PATH", tmp_path / "log.jsonl")
    with TestClient(main.app) as c:
        yield c


def post(client, features):
    return client.post("/predict", json={"features": features})


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "model_version": "1.1.0"}
    assert len(client.get("/model-info").json()["features"]) == 15


def test_full_request_matches_model(client):
    r = post(client, FULL).json()
    direct = joblib.load(OUT / "model.pkl").predict(prepare(pd.DataFrame([FULL])))[0]
    assert r["predicted_sale_price_usd"] == pytest.approx(direct, abs=0.01)
    assert r["missing_features"] == []


def test_missing_and_null(client):
    r = post(client, {**FULL, "Garage Area": None, "Kitchen Qual": ""})
    assert r.status_code == 200
    assert set(r.json()["missing_features"]) == {"Garage Area", "Kitchen Qual"}


@pytest.mark.parametrize("bad", [
    {"not_a_feature": 1}, {"Overall Qual": 99}, {"Overall Qual": True}, {"Lot Area": "abc"},
    {"Neighborhood": "Cairo"}, {"Gr Liv Area": None}, {}])
def test_invalid(client, bad):
    assert post(client, bad).status_code == 422


def test_quality_raises_price(client):
    low, high = (post(client, {**FULL, "Overall Qual": q}).json()["predicted_sale_price_usd"] for q in (4, 9))
    assert high > low


def test_monitoring_records_success_and_failure(client):
    post(client, {**FULL, "Lot Area": None})
    post(client, {"Overall Qual": 99})
    client.post("/predict", json={})
    client.get("/health")
    s = client.get("/monitoring/summary").json()
    assert (s["total_requests"], s["successful"], s["failed"]) == (3, 1, 2)
    assert s["missing_feature_counts"] == {"Lot Area": 1}
    first = json.loads(monitoring.LOG_PATH.read_text().splitlines()[0])
    assert first["latency_ms"] > 0 and first["prediction_usd"] > 0


def test_registry(tmp_path, monkeypatch):
    import mlflow
    from src.register_model import main as register
    uri = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    import src.register_model as rm
    import shutil
    shutil.copytree(ROOT / "models", tmp_path / "models")
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    version = register(uri)
    assert str(register(uri)) == str(version)
    loaded = mlflow.sklearn.load_model("models:/ames-house-price@champion")
    x = prepare(pd.DataFrame([FULL]))
    assert loaded.predict(x)[0] == pytest.approx(joblib.load(OUT / "model.pkl").predict(x)[0])
