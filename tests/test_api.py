import pytest
from fastapi.testclient import TestClient

from api import create_app
from model import FEATURES, save_model


def test_predict(sample_data, trained_pipeline, tmp_path):
    model_path = tmp_path / "model.pkl"
    save_model(trained_pipeline, model_path)
    X = sample_data[FEATURES].iloc[[0]]
    payload = X.iloc[0].to_dict()
    expected = trained_pipeline.predict(X)[0]

    # TestClient обращается к приложению напрямую, без запуска сервера.
    with TestClient(create_app(model_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(expected)


def test_predict_invalid_request(trained_pipeline, tmp_path):
    model_path = tmp_path / "model.pkl"
    save_model(trained_pipeline, model_path)

    with TestClient(create_app(model_path)) as client:
        response = client.post("/predict", json={"latitude": "not a number"})

    assert response.status_code == 422
