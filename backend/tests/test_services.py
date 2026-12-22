import subprocess
import threading

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.services import ServiceChecks, services_router


class FakeResponse:
    def __init__(self, status=200):
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("bad", request=None, response=None)


class FakeConn:
    def __init__(self, fail=False):
        self.fail = fail
        self.closed = False

    def execute(self, sql):
        if self.fail:
            raise RuntimeError("no")

    def close(self):
        self.closed = True


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def make(get=None, connect=None, run=None, database_url="postgresql:///friday", clock=None):
    return ServiceChecks(
        "http://llm", "http://voice", "http://embed", database_url,
        get=get or (lambda url, timeout: FakeResponse()),
        connect=connect or (lambda url, connect_timeout: FakeConn()),
        run=run or (lambda *a, **k: subprocess.CompletedProcess(a, 0, "", "")),
        clock=clock or Clock(),
    )


def test_all_up():
    urls = []

    def get(url, timeout):
        urls.append((url, timeout))
        return FakeResponse()

    assert make(get=get).status() == {"model": "up", "voice": "up", "embed": "up", "database": "up"}
    assert sorted(u for u, _ in urls) == ["http://embed/health", "http://llm/v1/models", "http://voice/health"]
    assert all(t == 1.0 for _, t in urls)


def test_each_down_on_error_or_timeout():
    for down in ("llm", "voice", "embed"):
        def get(url, timeout, down=down):
            if f"//{down}/" in url:
                raise httpx.ConnectTimeout("slow")
            return FakeResponse()

        status = make(get=get).status()
        key = {"llm": "model", "voice": "voice", "embed": "embed"}[down]
        assert status[key] == "down"
        assert [v for k, v in status.items() if k != key] .count("down") == 0
    assert make(get=lambda url, timeout: FakeResponse(500)).status()["model"] == "down"

    def bad_connect(url, connect_timeout):
        raise RuntimeError("refused")

    assert make(connect=bad_connect).status()["database"] == "down"
    assert make(connect=lambda url, connect_timeout: FakeConn(fail=True)).status()["database"] == "down"


def test_database_off_without_url():
    assert make(database_url=None).status()["database"] == "off"


def test_status_is_cached_for_two_seconds():
    clock = Clock()
    calls = []

    def get(url, timeout):
        calls.append(url)
        return FakeResponse()

    checks = make(get=get, clock=clock)
    checks.status()
    clock.now += 1.9
    checks.status()
    assert len(calls) == 3
    clock.now += 0.2
    checks.status()
    assert len(calls) == 6


def test_restart_runs_the_fixed_command():
    seen = []

    def run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    assert make(run=run).restart_voice() == (True, "voice server restarted")
    cmd, kwargs = seen[0]
    assert cmd == ["systemctl", "--user", "restart", "friday-voice"]
    assert kwargs["timeout"] == 30


def test_restart_failure_returns_the_message():
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "Unit not found.\n")

    assert make(run=run).restart_voice() == (False, "Unit not found.")

    def boom(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 30)

    ok, message = make(run=boom).restart_voice()
    assert not ok and message


def test_voice_restart_while_one_is_running_is_refused():
    started, release = threading.Event(), threading.Event()

    def run(cmd, **kwargs):
        started.set()
        release.wait(5)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    checks = make(run=run)
    app = FastAPI()
    app.include_router(services_router(checks))
    client = TestClient(app)
    first = []
    thread = threading.Thread(target=lambda: first.append(client.post("/api/services/voice/restart")))
    thread.start()
    assert started.wait(5)
    assert checks.restart_voice() == (False, "already restarting")
    second = client.post("/api/services/voice/restart")
    assert second.status_code == 409
    release.set()
    thread.join()
    assert first[0].status_code == 200 and first[0].json()["ok"] is True


def test_routes():
    app = FastAPI()
    app.include_router(services_router(make()))
    client = TestClient(app)
    assert client.get("/api/services").json() == {
        "services": {"model": "up", "voice": "up", "embed": "up", "database": "up"}
    }
    failing = FastAPI()
    failing.include_router(services_router(make(run=lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, "", "nope"))))
    response = TestClient(failing).post("/api/services/voice/restart")
    assert response.status_code == 500 and response.json() == {"ok": False, "message": "nope"}


def test_only_the_voice_restart_route_exists():
    app = FastAPI()
    app.include_router(services_router(make()))
    assert TestClient(app).post("/api/services/model/restart").status_code in (404, 405)
