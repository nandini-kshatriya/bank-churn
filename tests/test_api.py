import joblib
import pytest
from fastapi.testclient import TestClient

import api
from train import build_pipeline, candidate_models, split_data

VALID = api.Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture
def client(customers, tmp_path, monkeypatch):
    X_train, _, y_train, _ = split_data(customers)
    pipeline = build_pipeline(candidate_models()["XGBoost"]).fit(X_train, y_train)
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipeline}, path)
    monkeypatch.setattr(api, "MODEL_FILE", path)
    with TestClient(api.app) as client:
        yield client


def test_predict(client):
    body = client.post("/predict", json=VALID).json()
    assert 0 <= body["churn_risk"] <= 1
    assert isinstance(body["worth_contacting"], bool)
    assert len(body["main_reasons"]) == 3


@pytest.mark.parametrize("change", [{"Age": 5}, {"Geography": "Italy"}, {"Gender": "Male"}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/predict", json=VALID | change).status_code == 422


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODEL_FILE", tmp_path / "none.joblib")
    with TestClient(api.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/predict", json=VALID).status_code == 503
