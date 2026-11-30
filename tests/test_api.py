import pytest
from fastapi.testclient import TestClient

from fraud import config


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAUD_MODEL_SOURCE", "dummy")
    monkeypatch.setattr(config, "PREDICTION_LOG_PATH", tmp_path / "predictions.csv")
    from fraud.serving.app import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_and_log(client, fake_transactions):
    rows = fake_transactions[config.FEATURES].head(3).to_dict(orient="records")
    resp = client.post("/predict", json={"transactions": rows})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["predictions"]) == 3
    assert 0 <= body["predictions"][0]["fraud_probability"] <= 1
    assert config.PREDICTION_LOG_PATH.exists()


def test_missing_feature_rejected(client):
    resp = client.post("/predict", json={"transactions": [{"Time": 0.0}]})
    assert resp.status_code == 422


def test_missing_feature_error_names_the_field(client):
    resp = client.post("/predict", json={"transactions": [{"Time": 0.0}]})
    body = resp.json()
    assert "transactions.0.V1" in body["error"]
    assert body["detail"]  # FastAPI's usual error list is still there


def test_request_id_echoed(client):
    resp = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert resp.headers["X-Request-ID"] == "abc123"
    assert client.get("/health").headers["X-Request-ID"]  # generated when absent


def test_model_failure_returns_500(client, fake_transactions):
    from fraud.serving import app as app_module

    class BrokenModel:
        def predict_proba(self, X):
            raise ValueError("boom")

    app_module.STATE["loaded"].model = BrokenModel()
    rows = fake_transactions[config.FEATURES].head(2).to_dict(orient="records")
    resp = client.post("/predict", json={"transactions": rows})
    assert resp.status_code == 500
    assert "failed to score" in resp.json()["detail"]


def test_no_model_returns_503(client, fake_transactions):
    from fraud.serving import app as app_module

    app_module.STATE["loaded"] = None
    rows = fake_transactions[config.FEATURES].head(1).to_dict(orient="records")
    resp = client.post("/predict", json={"transactions": rows})
    assert resp.status_code == 503


def test_schema_violation_counted(client):
    from prometheus_client import REGISTRY

    def count() -> float:
        value = REGISTRY.get_sample_value(
            "fraud_schema_violations_total", {"path": "/predict"}
        )
        return value or 0.0

    before = count()
    client.post("/predict", json={"transactions": [{"Time": 0.0}]})
    client.post("/predict", json={"transactions": [{"Amount": "not a number"}]})
    assert count() == before + 2
    assert "fraud_schema_violations_total" in client.get("/metrics/").text


def test_startup_retries_until_model_loads(monkeypatch):
    """The first two loads fail (MLflow not up yet), the third succeeds."""
    from fraud.serving import app as app_module
    from fraud.serving.model_loader import DummyModel, LoadedModel

    calls = {"n": 0}

    def flaky_load():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("MLflow not ready")
        return LoadedModel(DummyModel(), "7", 0.5)

    monkeypatch.setattr(app_module, "load_model", flaky_load)
    monkeypatch.setenv("FRAUD_LOAD_RETRY_DELAY", "0")
    app_module._load_with_retry()
    assert calls["n"] == 3
    assert app_module.STATE["loaded"].version == "7"


def test_startup_gives_up_but_api_stays_up(monkeypatch):
    from fraud.serving import app as app_module

    def always_fail():
        raise ConnectionError("MLflow down")

    monkeypatch.setattr(app_module, "load_model", always_fail)
    monkeypatch.setenv("FRAUD_LOAD_RETRIES", "3")
    monkeypatch.setenv("FRAUD_LOAD_RETRY_DELAY", "0")
    with TestClient(app_module.app) as c:
        assert c.get("/health").json()["status"] == "no_model"


def test_health_explains_failed_load(monkeypatch):
    from fraud.serving import app as app_module

    def no_champion():
        raise LookupError("alias champion not found")

    monkeypatch.setattr(app_module, "load_model", no_champion)
    monkeypatch.setenv("FRAUD_LOAD_RETRIES", "1")
    with TestClient(app_module.app) as c:
        body = c.get("/health").json()
    assert body["status"] == "no_model"
    assert body["error"] == "LookupError: alias champion not found"


def test_health_has_no_error_when_loaded(client):
    assert "error" not in client.get("/health").json()


def test_reload_picks_up_new_champion(client, monkeypatch):
    """After retraining, POST /reload must switch the API to the new model version."""
    from fraud.serving import app as app_module
    from fraud.serving.model_loader import DummyModel, LoadedModel

    assert client.get("/health").json()["model_version"] == "dummy"
    monkeypatch.setattr(app_module, "load_model", lambda: LoadedModel(DummyModel(), "2", 0.3))
    body = client.post("/reload").json()
    assert body == {"status": "ok", "model_version": "2"}


def test_reload_recovers_after_failed_start(monkeypatch, fake_transactions):
    """Start with no model (registry empty), register one, reload, then predict."""
    from fraud.serving import app as app_module
    from fraud.serving.model_loader import DummyModel, LoadedModel

    def empty_registry():
        raise LookupError("no champion yet")

    monkeypatch.setattr(app_module, "load_model", empty_registry)
    monkeypatch.setenv("FRAUD_LOAD_RETRIES", "1")
    with TestClient(app_module.app) as c:
        assert c.get("/health").json()["status"] == "no_model"
        monkeypatch.setattr(app_module, "load_model", lambda: LoadedModel(DummyModel(), "1", 0.5))
        assert c.post("/reload").json()["status"] == "ok"
        rows = fake_transactions[config.FEATURES].head(1).to_dict(orient="records")
        assert c.post("/predict", json={"transactions": rows}).status_code == 200


def test_batch_of_1000_rows(client, fake_transactions):
    """A full 1,000-row batch is scored in one call and every row is logged."""
    import pandas as pd

    rows = fake_transactions[config.FEATURES].to_dict(orient="records")
    assert len(rows) == 1000
    resp = client.post("/predict", json={"transactions": rows})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 1000
    assert all(0 <= p["fraud_probability"] <= 1 for p in preds)
    logged = pd.read_csv(config.PREDICTION_LOG_PATH)
    assert len(logged) == 1000
    assert list(logged.columns[: len(config.FEATURES)]) == config.FEATURES


def test_batch_over_limit_rejected(client, fake_transactions):
    """The request schema caps a batch at 5,000 rows; larger batches get a 422."""
    row = fake_transactions[config.FEATURES].iloc[0].to_dict()
    resp = client.post("/predict", json={"transactions": [row] * 5001})
    assert resp.status_code == 422


def test_schema_violation_series_exists_at_zero_before_any_422():
    """The counter must be exported from startup so Prometheus can see it grow from 0.

    Runs in a fresh interpreter so no other test can have incremented it first.
    """
    import subprocess
    import sys

    code = (
        "from prometheus_client import REGISTRY; import fraud.serving.app; "
        "print(REGISTRY.get_sample_value('fraud_schema_violations_total', {'path': '/predict'}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "0.0"
