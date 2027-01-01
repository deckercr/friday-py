import json
import stat
import threading

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.pairing import Activity, Pairing, RequireKey, devices_router, main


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
        async for text in websocket.iter_text():
            await websocket.send_text(text)

    app.include_router(devices_router(pairing))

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


def test_only_paired_devices_are_answered_on_the_network(pairing, monkeypatch):
    from app.main import serve

    monkeypatch.setenv("FRIDAY_HOST", "0.0.0.0")
    ran = []
    run = lambda app, **options: ran.append((app, options))  # noqa: E731
    serve("app", pairing, run)
    assert ran[0] == ("app", {"host": "127.0.0.1", "port": 8000})
    pairing.add("laptop")
    serve("app", pairing, run)
    app, options = ran[1]
    assert isinstance(app, RequireKey)
    assert options == {"host": "0.0.0.0", "port": 8000, "ssl_certfile": str(pairing.cert), "ssl_keyfile": str(pairing.key)}


@pytest.mark.parametrize("damage", [lambda p: p.cert.unlink(), lambda p: p.key.unlink(), lambda p: p.cert.write_text("")])
def test_a_lost_certificate_keeps_her_closed_and_says_what_to_do(pairing, damage):
    from app.main import serve
    pairing.add("laptop")
    damage(pairing)
    ran = []
    with pytest.raises(SystemExit, match="client/pair.py"):
        serve("app", pairing, lambda app, **options: ran.append(app))
    assert not ran  # neither open nor without a key
    for path in (pairing.cert, pairing.key):
        path.unlink(missing_ok=True)
    pairing.add("laptop")  # what pair.py does
    serve("app", pairing, lambda app, **options: ran.append(app))
    assert isinstance(ran[0], RequireKey)


def test_pairing_one_device_never_brings_a_removed_one_back(pairing, monkeypatch):
    lost = pairing.add("lost")["key"]
    reading, go_on = threading.Event(), threading.Event()
    adding = Pairing(pairing.folder)
    load = adding._load

    def slow_load():
        devices = load()
        reading.set()
        go_on.wait(5)
        return devices

    monkeypatch.setattr(adding, "_load", slow_load)
    adder = threading.Thread(target=adding.add, args=("new",))
    adder.start()
    assert reading.wait(5)
    remover = threading.Thread(target=pairing.remove, args=("lost",))
    remover.start()
    remover.join(0.3)
    assert remover.is_alive()  # waits for the other change
    go_on.set()
    adder.join(5)
    remover.join(5)
    assert [name for name, _ in pairing.names()] == ["new"]
    assert not pairing.allows(f"Bearer {lost}")


def test_the_old_key_works_until_the_new_one_is_used(pairing):
    old = pairing.add("laptop")["key"]
    c = client(pairing)
    lost = c.post("/api/devices/new-key", headers=bearer(old)).json()["key"]
    new = c.post("/api/devices/new-key", headers=bearer(old)).json()["key"]
    assert not pairing.allows(f"Bearer {lost}")  # asked again: only the newest counts
    assert pairing.allows(f"Bearer {old}")
    assert pairing.allows(f"Bearer {new}")
    assert not pairing.allows(f"Bearer {old}")
    assert pairing.allows(f"Bearer {new}")
    assert new not in pairing._devices.read_text()


def test_devices_are_listed_without_keys(pairing):
    key = pairing.add("laptop")["key"]
    pairing.add("macbook")
    c = client(pairing)
    c.get("/api/status")
    c.get("/api/backups", headers=bearer("wrong"))
    with c.websocket_connect("/ws/session", headers=bearer(key)):
        answer = c.get("/api/devices", headers=bearer(key))
    laptop, macbook = answer.json()["devices"]
    assert laptop["this"] and laptop["connected"] and laptop["last_seen"]
    assert macbook == {"name": "macbook", "added": macbook["added"], "last_seen": None, "connected": False, "this": False}
    (refused,) = answer.json()["refused"]
    assert refused["count"] == 2 and refused["path"] == "/api/backups"
    assert "sha256" not in answer.text and key not in answer.text
    assert not c.get("/api/devices", headers=bearer(key)).json()["devices"][0]["connected"]


def test_removing_another_device_cuts_its_connection_but_never_your_own(pairing):
    mine, theirs = pairing.add("laptop")["key"], pairing.add("macbook")["key"]
    c = client(pairing)
    assert c.post("/api/devices/laptop/remove", headers=bearer(mine)).status_code == 409
    assert c.post("/api/devices/nobody/remove", headers=bearer(mine)).status_code == 404
    with c.websocket_connect("/ws/session", headers=bearer(theirs)) as ws:
        ws.receive_text()
        ws.send_text("still here")
        assert ws.receive_text() == "still here"
        assert c.post("/api/devices/macbook/remove", headers=bearer(mine)).json() == {"ok": True}
        ws.send_text("anyone?")
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()
    assert c.get("/api/status", headers=bearer(theirs)).status_code == 401
    assert pairing.allows(f"Bearer {mine}")


def test_an_old_connection_ends_when_its_name_is_paired_again(pairing):
    old = pairing.add("laptop")["key"]
    c = client(pairing)
    with c.websocket_connect("/ws/session", headers=bearer(old)) as ws:
        ws.receive_text()
        pairing.remove("laptop")
        pairing.add("laptop")
        ws.send_text("anyone?")
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()


def test_a_new_key_does_not_cut_an_open_conversation(pairing):
    old = pairing.add("laptop")["key"]
    c = client(pairing)
    with c.websocket_connect("/ws/session", headers=bearer(old)) as ws:
        ws.receive_text()
        new = c.post("/api/devices/new-key", headers=bearer(old)).json()["key"]
        assert c.get("/api/status", headers=bearer(new)).status_code == 200
        ws.send_text("still here")
        assert ws.receive_text() == "still here"


def test_a_new_key_is_refused_until_the_old_one_is_really_gone(pairing, monkeypatch):
    old = pairing.add("laptop")["key"]
    new = pairing.new_key(pairing.who(f"Bearer {old}"))

    def full(path, text):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr("app.pairing._write_private", full)
        assert not pairing.allows(f"Bearer {new}") and pairing.allows(f"Bearer {old}")
    assert pairing.allows(f"Bearer {new}") and not pairing.allows(f"Bearer {old}")


def test_no_new_key_for_a_pairing_that_was_replaced(pairing):
    before = pairing.who(f"Bearer {pairing.add('laptop')['key']}")
    after = pairing.add("laptop")["key"]
    with pytest.raises(ValueError):
        pairing.new_key(before)
    assert pairing.allows(f"Bearer {after}")


def test_a_device_paired_before_pairings_had_ids_still_works(pairing):
    key = pairing.add("laptop")["key"]
    devices = json.loads(pairing._devices.read_text())
    del devices["laptop"]["id"]
    pairing._devices.write_text(json.dumps(devices))
    c = client(pairing)
    with c.websocket_connect("/ws/session", headers=bearer(key)) as ws:
        ws.receive_text()
        ws.send_text("hello")
        assert ws.receive_text() == "hello"
    assert c.post("/api/devices/new-key", headers=bearer(key)).status_code == 200


def test_activity_survives_a_restart_and_forgets_after_a_day(tmp_path):
    now = [1000.0]
    path = tmp_path / "activity.json"
    activity = Activity(path, clock=lambda: now[0])
    activity.refuse("10.0.0.9", "/api/status")
    now[0] += 60
    activity.seen("laptop")
    again = Activity(path, clock=lambda: now[0])
    assert again.last_seen == {"laptop": 1060.0} and again.refused()[0]["count"] == 1
    now[0] += 24 * 3600
    assert again.refused() == []
    path.write_text("damaged")
    assert Activity(path).refused() == []


def test_a_flood_of_refusals_stays_small(tmp_path):
    activity = Activity(tmp_path / "activity.json")
    for i in range(5000):
        activity.refuse("10.0.0.9", "/x" * 500)
    assert activity.refused()[0]["count"] == 200
    assert (tmp_path / "activity.json").stat().st_size < 50_000


def test_the_activity_file_alone_does_not_count_as_paired(pairing):
    pairing.folder.mkdir(parents=True)
    pairing.activity.seen("laptop")
    assert not pairing.closed
