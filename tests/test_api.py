from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


# ==========================================================
# HOME PAGE
# ==========================================================

def test_home():

    response = client.get("/")

    assert response.status_code == 200


# ==========================================================
# HEALTH ENDPOINT
# ==========================================================

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model"] == "loaded"


# ==========================================================
# PREDICTION ENDPOINT
# ==========================================================

def test_predict():

    payload = {

        "Administrative": 2,
        "Administrative_Duration": 45,

        "Informational": 1,
        "Informational_Duration": 15,

        "ProductRelated": 35,
        "ProductRelated_Duration": 950,

        "BounceRates": 0.01,
        "ExitRates": 0.03,

        "PageValues": 25,
        "SpecialDay": 0,

        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,

        "Weekend": False,

        "Month": "Nov",

        "VisitorType": "Returning_Visitor"

    }

    response = client.post(
        "/predict",
        data=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert "purchase_probability" in result

    assert "prediction" in result

    assert "message" in result

    assert "threshold" in result