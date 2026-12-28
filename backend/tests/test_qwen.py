import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.server import unix_serve
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import unix_connect as unix_page

import app.qwen as qwen
from app.activity import TurnActivity
from app.pairing import Pairing, RequireKey
from app.qwen import HoldBox, qwen_router


@pytest.fixture
def gate(tmp_path):
    """A stand-in gate: repeats what it hears and tells how it was opened."""
    path, seen, ready, over = tmp_path / "screen.sock", [], threading.Event(), None

    async def screen(ws):
        seen.append(ws.request.path)
        try:
            async for message in ws:
                if message == b"end":
                    await ws.send('{"type":"ended"}')
                    return
                await ws.send(message)
        except ConnectionClosed:
            pass
        seen.append("left")

    async def http(connection, request):
        if request.path == "/state":
            return connection.respond(200, '{"working": true}')

    async def run():
        nonlocal over
        over = asyncio.Event()
        async with unix_serve(screen, str(path), process_request=http):
            loop.append(asyncio.get_running_loop())
            ready.set()
            await over.wait()

    loop = []
    thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
    thread.start()
    assert ready.wait(5)
    yield path, seen
    loop[0].call_soon_threadsafe(over.set)
    thread.join(5)


def client(path):
    app = FastAPI()
    app.include_router(qwen_router(path))
    return TestClient(app)


def test_the_screen_is_passed_on_unread(gate):
    path, seen = gate
    with client(path).websocket_connect("/api/qwen/screen?start=new") as ws:
        ws.send_bytes(bytes(range(256)))
        assert ws.receive_bytes() == bytes(range(256))
        ws.send_text('{"type":"size","cols":80,"rows":24}')
        assert json.loads(ws.receive_text())["cols"] == 80
        ws.send_bytes(b"end")
        assert ws.receive_json() == {"type": "ended"}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_bytes()
    assert seen[0] == "/screen?start=new"


@pytest.mark.parametrize("politely", [True, False])
def test_a_page_that_leaves_lets_the_gate_know(gate, tmp_path, politely):
    """Against a real server: the test client ends its loop before a goodbye is through."""
    path, seen = gate
    app = FastAPI()
    app.include_router(qwen_router(path))
    server = uvicorn.Server(uvicorn.Config(app, uds=str(tmp_path / "back.sock"), log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    page = unix_page(str(tmp_path / "back.sock"), "ws://x/api/qwen/screen")
    page.send(b"x")
    assert page.recv(5) == b"x"
    if politely:
        page.close()
    else:
        page.socket.shutdown(socket.SHUT_RDWR)  # the laptop is gone
    while "left" not in seen and time.monotonic() < deadline:
        time.sleep(0.01)
    server.should_exit = True
    thread.join(5)
    assert seen == ["/screen?start=attach", "left"]


def test_a_page_that_goes_quiet_is_closed(gate, monkeypatch):
    monkeypatch.setattr(qwen, "QUIET_SECONDS", 0.2)
    with client(gate[0]).websocket_connect("/api/qwen/screen") as ws:
        with pytest.raises(WebSocketDisconnect):
            ws.receive_bytes()


def test_other_starts_are_refused(gate):
    with client(gate[0]).websocket_connect("/api/qwen/screen?start=rm") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_bytes()
    assert closed.value.code == 1008 and gate[1] == []


@pytest.mark.parametrize("origin", ["http://evil.example", "http://testserver", "null"])
def test_no_web_page_gets_the_screen(gate, origin):
    with pytest.raises(WebSocketDisconnect):
        with client(gate[0]).websocket_connect("/api/qwen/screen", headers={"Origin": origin}):
            pass
    assert gate[1] == []


def test_state_and_no_gate(gate, tmp_path):
    assert client(gate[0]).get("/api/qwen/state").json() == {"working": True}
    nobody = client(tmp_path / "none.sock")
    assert nobody.get("/api/qwen/state").json() == {"working": False}
    with nobody.websocket_connect("/api/qwen/screen") as ws:
        assert ws.receive_json()["type"] == "problem"


def test_a_removed_device_stops_watching(gate, tmp_path):
    pairing = Pairing(tmp_path / "pairing")
    key = pairing.add("laptop")["key"]
    app = FastAPI()
    app.include_router(qwen_router(gate[0]))
    http = TestClient(RequireKey(app, pairing))
    with pytest.raises(WebSocketDisconnect):
        with http.websocket_connect("/api/qwen/screen"):
            pass
    with http.websocket_connect("/api/qwen/screen", headers={"Authorization": f"Bearer {key}"}) as ws:
        ws.send_bytes(b"x")
        ws.receive_bytes()
        pairing.remove(pairing.names()[0][0])
        ws.send_text('{"type":"here"}')
        with pytest.raises(WebSocketDisconnect):
            ws.receive_bytes()


class Told(list):
    def until(self, wanted, seconds=3):
        deadline = time.monotonic() + seconds
        while list(self) != wanted and time.monotonic() < deadline:
            time.sleep(0.005)
        assert list(self) == wanted


@pytest.fixture
def quick(monkeypatch):
    for name, value in (("RENEW_SECONDS", 0.2), ("AFTER_SECONDS", 0.1), ("HEARD_SECONDS", 0.3)):
        monkeypatch.setattr(HoldBox, name, value)


def test_the_box_is_held_from_the_first_word_until_after_the_turn(quick):
    told = Told()
    activity = TurnActivity(box=HoldBox(post=told.append))
    activity.heard()
    told.until(["hold"])
    with activity.turn():
        told.until(["hold", "hold"])  # renewed
    told.until(["hold", "hold", "release"])
    time.sleep(0.3)
    assert told == ["hold", "hold", "release"]


def test_someone_heard_during_a_turn_keeps_the_box_held_after_it():
    now = [100.0]
    box = HoldBox(post=lambda what: None, clock=lambda: now[0])
    box.heard()
    box.start()
    now[0] += 2
    box.stop()
    assert box._until == 107.0  # her own words don't count again
    box.start()
    box.heard()
    now[0] += 2
    box.stop()
    assert box._until == 132.0


def test_a_failed_turn_and_one_that_never_comes_let_go_too(quick):
    told = Told()
    activity = TurnActivity(box=HoldBox(post=told.append))
    with pytest.raises(ValueError):
        with activity.turn():
            told.until(["hold"])
            raise ValueError
    told.until(["hold", "release"])
    del told[:]
    activity.heard()
    deadline = time.monotonic() + 3
    while "release" not in told and time.monotonic() < deadline:
        time.sleep(0.01)
    assert told[-1] == "release"


def test_a_missing_gate_never_reaches_the_turn(quick, tmp_path, caplog):
    caplog.set_level("INFO")
    activity = TurnActivity(box=HoldBox(tmp_path / "none.sock"))
    for _ in range(2):
        with activity.turn():
            time.sleep(0.05)
    time.sleep(0.4)
    assert caplog.text.count("can't be held back") == 1


def test_a_turn_with_no_box():
    activity = TurnActivity()
    activity.heard()
    with activity.turn():
        assert activity.busy()
