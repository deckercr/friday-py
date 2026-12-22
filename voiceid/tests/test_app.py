import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceid_server.app import create_app

HEADERS = {"content-type": "application/octet-stream"}


class FakeEmbedder:
    model_name = "wespeaker-resnet34-LM"

    def __init__(self, raw=None):
        self.raw = np.zeros(256, np.float32) if raw is None else raw
        if raw is None:
            self.raw[0] = 1.0

    def embed(self, pcm):
        return self.raw


def silence(seconds):
    return np.zeros(int(16000 * seconds), "<i2").tobytes()


@pytest.fixture
def client():
    return TestClient(create_app(FakeEmbedder()))


def test_health_reports_model(client):
    r = client.get("/health")
    assert r.json() == {"status": "ok", "model": "wespeaker-resnet34-LM", "dim": 256}


def test_embed_returns_unit_vector_and_seconds(client):
    r = client.post("/embed", content=silence(2), headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["seconds"] == 2.0
    assert body["model"] == "wespeaker-resnet34-LM"
    assert len(body["embedding"]) == 256
    assert abs(np.linalg.norm(body["embedding"]) - 1) < 1e-5


def test_embed_rejects_empty_odd_and_short_audio(client):
    for body in (b"", b"\x00", silence(0.4)):
        assert client.post("/embed", content=body, headers=HEADERS).status_code == 400


def test_embed_rejects_over_60_seconds(client):
    assert client.post("/embed", content=silence(61), headers=HEADERS).status_code == 413


def test_embed_normalises_the_model_output():
    raw = np.zeros(256, np.float32)
    raw[0], raw[1] = 3, 4
    c = TestClient(create_app(FakeEmbedder(raw)))
    emb = c.post("/embed", content=silence(1), headers=HEADERS).json()["embedding"]
    assert emb[0] == pytest.approx(0.6) and emb[1] == pytest.approx(0.8)
    assert all(v == 0 for v in emb[2:])
