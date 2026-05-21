from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "docs" in data


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")
    assert "model_loaded" in response.json()


def test_predict_low_risk():
    response = client.post(
        "/predict",
        json={"tenure": 60, "monthly_charges": 30.0, "num_products": 3, "has_support": 1},
    )
    assert response.status_code == 200
    body = response.json()
    assert "churn_probability" in body
    assert "churn_risk" in body
    assert body["churn_risk"] in ("Faible", "Modéré", "Élevé")


def test_predict_high_risk():
    response = client.post(
        "/predict",
        json={"tenure": 1, "monthly_charges": 115.0, "num_products": 1, "has_support": 0},
    )
    assert response.status_code == 200
    assert "churn_probability" in response.json()


def test_predict_invalid_payload():
    response = client.post(
        "/predict",
        json={"tenure": "not_a_number", "monthly_charges": 50.0},
    )
    assert response.status_code == 422


def test_predict_missing_field():
    response = client.post("/predict", json={"tenure": 12})
    assert response.status_code == 422
