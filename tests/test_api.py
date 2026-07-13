"""Phase 3 acceptance: health, predict, validation (422), batch."""

from fastapi.testclient import TestClient

from src.app import app

VALID = {
    "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
    "weekday": 1, "workingday": 1, "weathersit": 1,
    "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.19,
    "lag_1": 300.0, "lag_24": 420.0, "lag_168": 400.0,
    "roll_mean_24": 210.5, "roll_std_24": 150.2,
}


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["n_features"] == 17


def test_predict_valid_returns_number():
    with TestClient(app) as c:
        r = c.post("/predict", json=VALID)
        assert r.status_code == 200
        pred = r.json()["predicted_cnt"]
        assert isinstance(pred, (int, float)) and pred >= 0
        assert r.json()["latency_ms"] >= 0


def test_predict_invalid_returns_422():
    with TestClient(app) as c:
        # out-of-range hour
        assert c.post("/predict", json={**VALID, "hr": 99}).status_code == 422
        # missing required field
        bad = {k: v for k, v in VALID.items() if k != "temp"}
        assert c.post("/predict", json=bad).status_code == 422
        # wrong type
        assert c.post("/predict", json={**VALID, "temp": "hot"}).status_code == 422


def test_predict_batch():
    with TestClient(app) as c:
        r = c.post("/predict/batch", json={"items": [VALID, {**VALID, "hr": 3}]})
        assert r.status_code == 200
        body = r.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2
        assert all(p >= 0 for p in body["predictions"])


def test_drift_endpoints():
    # /drift always returns 200 and links the report (summary present or not).
    with TestClient(app) as c:
        r = c.get("/drift")
        assert r.status_code == 200
        assert r.json()["report_url"] == "/drift-report"
        # report is 200 when generated, 404 before any run — both are valid.
        assert c.get("/drift-report").status_code in (200, 404)
