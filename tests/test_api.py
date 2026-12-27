import math
from pathlib import Path

from fastapi.testclient import TestClient

from api import main
from api.main import app

SAMPLE = dict(server="db01", cpu_pct=5, mem_pct=20, disk_pct=30, load1=0.2,
              net_rx_kbps=1, net_tx_kbps=1)


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(main, "state", {"model": None, "meta": {}})
    with TestClient(app) as client:
        assert not client.get("/health").json()["model_loaded"]
        assert client.post("/predict", json=SAMPLE).status_code == 503


def test_failed_reload_keeps_serving(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(Path(__file__).resolve().parents[1] / "models/current"))
    with TestClient(app) as client:
        original = client.post("/predict", json=SAMPLE)
        assert original.status_code == 200
        monkeypatch.setenv("MODEL_DIR", str(tmp_path))
        (tmp_path / "metadata.json").write_text("broken")
        assert client.post("/reload").status_code == 404
        assert client.post("/predict", json=SAMPLE).json() == original.json()
        for invalid in ({"server": "unknown"}, {"load1": -1}, {"mem_pct": 101}):
            assert client.post("/predict", json=SAMPLE | invalid).status_code == 422
        metrics = client.get("/metrics").text
        assert 'anomaly_predictions_total{' in metrics
        assert 'anomaly_rate_5m{server="db01"}' in metrics
        assert 'anomaly_last_prediction_timestamp_seconds{server="db01"}' in metrics


def test_bundled_model_can_predict(monkeypatch):
    model_dir = Path(__file__).resolve().parents[1] / "models" / "current"
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is True
        response = client.post(
            "/predict",
            json={
                "server": "web01",
                "cpu_pct": 3.0,
                "mem_pct": 23.0,
                "disk_pct": 21.0,
                "load1": 0.2,
                "net_rx_kbps": 1.0,
                "net_tx_kbps": 1.0,
            },
        )
        assert response.status_code == 200
        result = response.json()
        assert result["server"] == "web01"
        assert result["model_version"] == health["model_version"]
        assert isinstance(result["anomaly"], bool)
        assert math.isfinite(result["score"])
