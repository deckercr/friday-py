import contextlib
import gc
import socket
import threading
import time

import httpx
import numpy as np
import uvicorn
from fastapi.testclient import TestClient

from voice_server.app import create_app
from voice_server.pcm import to_pcm16

CHUNKS = [np.array([0.1, -0.1], np.float32), np.array([0.2, 0.0], np.float32)]


class FakeEngine:
    sample_rate = 32000

    def __init__(self):
        self.texts = []
        self.speeds = []

    def stream(self, text, speed=None):
        self.texts.append(text)
        self.speeds.append(speed)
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
        def stream(self, text, speed=None):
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


@contextlib.contextmanager
def live_server(engine):
    """A real uvicorn server on a free port, so disconnects cancel like in production."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(engine), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 5
    while not server.started and time.time() < deadline:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(5)


def test_lock_released_when_client_disconnects_before_first_chunk():
    release = threading.Event()
    closed = threading.Event()

    class SlowFirstEngine(FakeEngine):
        def stream(self, text, speed=None):
            self.texts.append(text)
            try:
                if text.startswith("One"):
                    release.wait(10)
                yield CHUNKS[0]
                yield CHUNKS[1]
            finally:
                if text.startswith("One"):
                    closed.set()

    # Garbage collection would close the abandoned generator and hide the bug.
    gc.disable()
    try:
        with live_server(SlowFirstEngine()) as url:
            with contextlib.suppress(httpx.ReadTimeout):
                httpx.post(f"{url}/speak", json={"text": "One."}, timeout=0.3)
            release.set()
            response = httpx.post(f"{url}/speak", json={"text": "Two."}, timeout=5)
            assert response.status_code == 200
            assert response.content == b"".join(to_pcm16(c, 8.5) for c in CHUNKS)
            assert closed.wait(5), "first generator was never closed"
    finally:
        gc.enable()


def test_engine_error_mid_stream_ends_response_and_releases_lock():
    class FailingEngine(FakeEngine):
        def stream(self, text, speed=None):
            self.texts.append(text)
            yield CHUNKS[0]
            if text.startswith("One"):
                raise RuntimeError("boom")
            yield CHUNKS[1]

    client = TestClient(create_app(FailingEngine()))
    first = client.post("/speak", json={"text": "One."})
    assert first.status_code == 200
    assert first.content == to_pcm16(CHUNKS[0], 8.5)
    second = client.post("/speak", json={"text": "Two."})
    assert second.content == b"".join(to_pcm16(c, 8.5) for c in CHUNKS)


def test_speak_passes_speed_to_the_engine():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    client.post("/speak", json={"text": "Hello.", "speed": 1.2})
    client.post("/speak", json={"text": "Hello."})
    assert engine.speeds == [1.2, None]


def test_speak_rejects_speed_out_of_range():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    for bad in (0.4, 1.6):
        assert client.post("/speak", json={"text": "Hello.", "speed": bad}).status_code == 422
    assert engine.texts == []
