import json
import stat

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.pairing import Pairing, RequireKey, main


@pytest.fixture
def pairing(tmp_path):
    return Pairing(tmp_path / "pairing")


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def client(pairing):
    app = FastAPI()

    @app.get("/api/status")
    def status():
        return {"ok": True}

    @app.websocket("/ws/session")
    async def session(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()

    return TestClient(RequireKey(app, pairing))


def test_open_until_something_is_paired_and_closed_for_good_after(pairing):
    assert not pairing.closed
    pairing.add("laptop")
    assert pairing.closed
    pairing.remove("laptop")
    assert pairing.closed


@pytest.mark.parametrize("lost", ["cert", "key", "_devices"])
def test_losing_a_file_never_opens_the_door(pairing, lost):
    pairing.add("laptop")
    getattr(pairing, lost).unlink()
    assert pairing.closed


def test_only_the_key_gets_in(pairing):
    key = pairing.add("laptop")["key"]
    c = client(pairing)
    assert c.get("/api/status", headers=bearer(key)).json() == {"ok": True}
    for headers in ({}, bearer("wrong"), bearer(""), {"Authorization": key}, {"Authorization": f"Basic {key}"}):
        assert c.get("/api/status", headers=headers).status_code == 401
    with c.websocket_connect("/ws/session", headers=bearer(key)) as ws:
        assert ws.receive_text() == "hello"
    for headers in ({}, bearer("wrong")):
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect("/ws/session", headers=headers):
                pass


def test_removing_or_pairing_again_ends_the_old_key_at_once(pairing):
    old = pairing.add("laptop")["key"]
    other = pairing.add("macbook")["key"]
    assert pairing.allows(f"Bearer {old}") and pairing.allows(f"Bearer {other}")
    new = pairing.add("laptop")["key"]
    assert not pairing.allows(f"Bearer {old}") and pairing.allows(f"Bearer {new}")
    assert pairing.remove("laptop") and not pairing.remove("laptop")
    assert not pairing.allows(f"Bearer {new}") and pairing.allows(f"Bearer {other}")


@pytest.mark.parametrize("text", ["not json", "[]", '{"laptop": 5}', '{"laptop": {}}', ""])
def test_a_damaged_list_lets_nobody_in(pairing, text):
    key = pairing.add("laptop")["key"]
    assert pairing.allows(f"Bearer {key}")
    pairing._devices.write_text(text)
    assert not pairing.allows(f"Bearer {key}")
    with pytest.raises(ValueError):
        pairing.add("other")


def test_files_are_private_and_the_key_is_not_kept(pairing):
    key = pairing.add("laptop")["key"]
    assert stat.S_IMODE(pairing.folder.stat().st_mode) == 0o700
    for path in (pairing.key, pairing._devices):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert key not in path.read_text()


def test_the_certificate_stays_when_another_device_is_paired(pairing):
    assert pairing.add("a")["certificate"] == pairing.add("b")["certificate"]


@pytest.mark.parametrize("name", ["", "two words", "../x", "-x", "a" * 65, "x;rm"])
def test_bad_names_are_refused(pairing, name):
    with pytest.raises(ValueError):
        pairing.add(name)


def test_command_line(pairing, capsys):
    assert main(["add", "laptop"], pairing) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"device", "key", "certificate"}
    assert main(["list"], pairing) == 0
    assert "laptop" in capsys.readouterr().out
    assert main(["remove", "laptop"], pairing) == 0
    assert main(["remove", "laptop"], pairing) == 1
    assert main(["add", "two words"], pairing) == 1


def test_the_backend_is_encrypted_once_paired(pairing):
    from app.main import serve

    ran = []
    run = lambda app, **options: ran.append((app, options))  # noqa: E731
    serve("app", pairing, run)
    assert ran[0][0] == "app" and "ssl_certfile" not in ran[0][1]
    pairing.add("laptop")
    serve("app", pairing, run)
    app, options = ran[1]
    assert isinstance(app, RequireKey)
    assert options["ssl_certfile"] == str(pairing.cert) and options["ssl_keyfile"] == str(pairing.key)
    assert options["port"] == 8000
