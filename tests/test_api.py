from pathlib import Path

from fastapi.testclient import TestClient

from app.config import AppSettings, RuntimeConfig
from app.main import create_app


class FakeASRService:
    def __init__(self):
        self.runtime = RuntimeConfig(device="cpu", dtype="fp32")
        self.model_loaded = True
        self.load_error = None

    def health(self):
        return {
            "status": "healthy",
            "model_loaded": True,
            "model": "Qwen/Qwen3-ASR-0.6B",
            "device": "cpu",
            "load_error": None,
        }


def test_health_endpoint_exposes_model_state(tmp_path: Path):
    settings = AppSettings(data_root=tmp_path)
    app = create_app(settings=settings, asr_service=FakeASRService(), start_worker=False)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_root_endpoint_serves_frontend(tmp_path: Path):
    settings = AppSettings(data_root=tmp_path)
    app = create_app(settings=settings, asr_service=FakeASRService(), start_worker=False)
    client = TestClient(app)

    response = client.get("/")
    assert response.status_code == 200
    assert "Qwen3-ASR Server" in response.text


def test_submit_rejects_when_queue_full(tmp_path: Path):
    settings = AppSettings(data_root=tmp_path, queue_max=0)
    app = create_app(settings=settings, asr_service=FakeASRService(), start_worker=False)
    client = TestClient(app)

    response = client.post(
        "/submit",
        files={"audio": ("sample.wav", b"wave", "audio/wav")},
    )
    assert response.status_code == 503
    assert response.json()["max_size"] == 0
