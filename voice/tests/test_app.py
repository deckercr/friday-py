import threading

import numpy as np
from fastapi.testclient import TestClient

from voice_server.app import create_app
from voice_server.pcm import to_pcm16

CHUNKS = [np.array([0.1, -0.1], np.float32), np.array([0.2, 0.0], np.float32)]


class FakeEngine:
    sample_rate = 32000

    def __init__(self):
        self.texts = []

    def stream(self, text):
        self.texts.append(text)
        yield from CHUNKS


def test_speak_streams_pcm_with_rate():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/speak", json={"text": "Hello."})
    assert response.status_code == 200
    assert response.headers["x-sample-rate"] == "32000"
    assert response.content == b"".join(to_pcm16(c, 8.5) for c in CHUNKS)


def test_speak_prepares_text():
    engine = FakeEngine()
    TestClient(create_app(engine)).post("/speak", json={"text": "Awww,  I'm Friday."})
    assert engine.texts == ["Aw, I'm Friday."]


def test_speak_rejects_empty_text():
    engine = FakeEngine()
    response = TestClient(create_app(engine)).post("/speak", json={"text": "   "})
    assert response.status_code == 400
    assert engine.texts == []


def test_lock_released_after_client_disconnect():
    class EndlessEngine(FakeEngine):
        def stream(self, text):
            self.texts.append(text)
            while True:
                yield CHUNKS[0]

    engine = EndlessEngine()
    client = TestClient(create_app(engine))
    with client.stream("POST", "/speak", json={"text": "One."}) as response:
        next(response.iter_bytes())
    done = threading.Event()

    def second():
        with client.stream("POST", "/speak", json={"text": "Two."}) as response:
            next(response.iter_bytes())
        done.set()

    threading.Thread(target=second, daemon=True).start()
    assert done.wait(5), "second request blocked: lock not released"


def test_health_ok():
    assert TestClient(create_app(FakeEngine())).get("/health").status_code == 200
