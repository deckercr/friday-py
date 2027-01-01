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


def make(get=None, connect=None, run=None, database_url="postgresql:///friday", clock=None,
         voiceid_url=""):
    return ServiceChecks(
        "http://llm", "http://voice", "http://embed", database_url, voiceid_url,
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
        "services": {"model": "up", "voice": "up", "embed": "up", "database": "up"},
        "details": {"model": None, "embed": None, "database": None},
    }
    failing = FastAPI()
    failing.include_router(services_router(make(run=lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, "", "nope"))))
    response = TestClient(failing).post("/api/services/voice/restart")
    assert response.status_code == 500 and response.json() == {"ok": False, "message": "nope"}


def test_only_the_voice_restart_route_exists():
    app = FastAPI()
    app.include_router(services_router(make()))
    assert TestClient(app).post("/api/services/model/restart").status_code in (404, 405)


class JsonResponse(FakeResponse):
    lookups = 0  # json() is only read by detail lookups, never by status checks

    def __init__(self, body):
        super().__init__()
        self._body = body

    def json(self):
        JsonResponse.lookups += 1
        return self._body


class RowConn(FakeConn):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    def execute(self, sql):
        row = self.rows.get(sql)
        return type("Cursor", (), {"fetchone": lambda self_: row})()


def models_get(llm_id, embed_id):
    def get(url, timeout):
        if url == "http://llm/v1/models":
            return JsonResponse({"data": [{"id": llm_id}]})
        if url == "http://embed/v1/models":
            return JsonResponse({"data": [{"id": embed_id}]})
        return FakeResponse()

    return get


DB_ROWS = {"show server_version": ("18.1 (Debian 18.1-1)",),
           "select extversion from pg_extension where extname = 'vector'": ("0.8.1",)}


def test_details_show_readable_names_and_database():
    checks = make(get=models_get("/home/x/models/qwen4/Qwen4-35B-A3B-Balanced.strata", "Qwen3-Embedding-0.6B-Q8_0.gguf"),
                  connect=lambda url, connect_timeout: RowConn(DB_ROWS))
    assert checks.details() == {"model": "Qwen4-35B-A3B-Balanced", "embed": "Qwen3-Embedding-0.6B-Q8_0",
                                "database": "PostgreSQL 18.1 + pgvector 0.8.1"}


def test_details_database_without_pgvector():
    rows = {**DB_ROWS, "select extversion from pg_extension where extname = 'vector'": None}
    checks = make(connect=lambda url, connect_timeout: RowConn(rows))
    assert checks.details()["database"] == "PostgreSQL 18.1"


def test_details_null_when_down_off_or_unexpected():
    def bad_get(url, timeout):
        if "/v1/models" in url and "llm" in url:
            raise httpx.ConnectTimeout("slow")
        return JsonResponse({"unexpected": 1})

    checks = make(get=bad_get, connect=lambda url, connect_timeout: FakeConn(fail=True))
    assert checks.details() == {"model": None, "embed": None, "database": None}
    assert make(database_url="").details()["database"] is None


def test_details_are_cached_for_a_minute_and_never_change_status():
    JsonResponse.lookups = 0
    clock = Clock()
    checks = make(get=lambda url, timeout: JsonResponse({"data": [{"id": "m"}]}), clock=clock)
    checks.details()
    checks.details()
    assert JsonResponse.lookups == 2  # llm and embed once each
    clock.now += 61
    checks.details()
    assert JsonResponse.lookups == 4
    failing = make(get=lambda url, timeout: FakeResponse())  # no json(): details null, status up
    assert failing.details()["model"] is None
    assert failing.status()["model"] == "up"


def test_services_endpoint_includes_details():
    app = FastAPI()
    app.include_router(services_router(make(get=models_get("a/b/c.gguf", "e.gguf"),
                                            connect=lambda url, connect_timeout: RowConn(DB_ROWS))))
    body = TestClient(app).get("/api/services").json()
    assert body["services"]["model"] == "up"
    assert body["details"]["model"] == "c" and body["details"]["embed"] == "e"


def test_null_details_are_retried_after_five_seconds_and_down_services_are_not_asked():
    JsonResponse.lookups = 0
    clock = Clock()
    state = {"llm_up": False}

    def get(url, timeout):
        if "llm" in url and not state["llm_up"]:
            raise httpx.ConnectTimeout("down")
        return JsonResponse({"data": [{"id": "m.gguf"}]})

    checks = make(get=get, clock=clock)
    assert checks.details()["model"] is None
    assert JsonResponse.lookups == 1  # only embed was asked; the down model was not
    state["llm_up"] = True
    clock.now += 1
    assert checks.details()["model"] is None  # null cached a few seconds
    clock.now += 6
    assert checks.details()["model"] == "m"
    assert JsonResponse.lookups == 2
    clock.now += 30
    assert checks.details()["model"] == "m"
    assert JsonResponse.lookups == 2  # good values kept for a minute


def test_services_reports_voiceid_up_and_its_model():
    urls = []

    def get(url, timeout):
        urls.append(url)
        if url == "http://voiceid/health":
            return JsonResponse({"model": "wespeaker-resnet34-LM"})
        return FakeResponse()

    checks = make(get=get, voiceid_url="http://voiceid/")
    assert checks.status()["voiceid"] == "up"
    assert checks.details()["voiceid"] == "wespeaker-resnet34-LM"
    assert "http://voiceid/health" in urls


def test_services_reports_voiceid_down():
    def get(url, timeout):
        if "voiceid" in url:
            raise httpx.ConnectError("refused")
        return FakeResponse()

    checks = make(get=get, voiceid_url="http://voiceid")
    assert checks.status()["voiceid"] == "down"
    assert checks.details()["voiceid"] is None
