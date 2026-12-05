# tests/test_api.py
from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/")
    assert response.status_code in [200, 503]  # 200 if model loaded, 503 if fallback/missing
    data = response.json()
    assert "status" in data
    assert "service" in data

def test_predict_endpoint_success_mock():
    # Test POST request with financial text payload
    payload = {
        "text": "Company reports record quarterly revenue growth and expanding operating margins."
    }
    response = client.post("/predict", json=payload)
    
    # If the model artifact hasn't been trained yet locally, it will return 503. 
    # Once trained (`python src/train.py`), it will return 200 with sentiment prediction.
    if response.status_code == 200:
        data = response.json()
        assert "prediction_label" in data
        assert "sentiment" in data
        assert "latency_ms" in data
        assert data["text"] == payload["text"]
    else:
        assert response.status_code == 503