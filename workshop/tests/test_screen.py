import asyncio
import json
import sys

import httpx
import pytest
import uvicorn
from websockets.asyncio.client import unix_connect

from gate import screen
from gate.hold import Hold
from gate.screen import ScreenGate, clamp

ECHO = """
import os, signal, sys, tty
tty.setraw(0)
def told(*a):
    c = os.get_terminal_size(0); os.write(1, f"<{c.columns}x{c.lines}>".encode())
signal.signal(signal.SIGWINCH, told); told()
while True:
    data = os.read(0, 4096)
    if data == b"q" or not data: break
    if b"9999~" in data: os.write(1, b"left"); open(sys.argv[1], "a").write("left\\n"); break
    os.write(1, data)
"""


class Viewer:
    """A WebSocket held by hand."""

    def __init__(self, gate, start="new", path="/screen", size=(100, 30)):
        self.inbox, self.shown, self.said, self.closed = asyncio.Queue(), b"", [], None
        self.inbox.put_nowait({"type": "websocket.connect"})
        if size:
            self.tell({"type": "size", "cols": size[0], "rows": size[1]})
        scope = {"type": "websocket", "path": path, "query_string": f"start={start}".encode()}
        self.task = asyncio.ensure_future(gate(scope, self.inbox.get, self._send))

    async def _send(self, message):
        if message["type"] == "websocket.close":
            self.closed = message["code"]
        elif message.get("bytes"):
            self.shown += message["bytes"]
        elif message.get("text"):
            self.said.append(json.loads(message["text"]))

    def tell(self, message):
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    def type(self, data):
        self.inbox.put_nowait({"type": "websocket.receive", "bytes": data})

    async def until(self, done):
        async with asyncio.timeout(5):
            while not done():
                await asyncio.sleep(0.01)

    async def leave(self):
        self.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(self.task, 8)


def make(tmp_path, running=True, session=True, code=ECHO, **kw):
    async def ask():
        return {"running": running, "session": session}
    return ScreenGate(Hold(), ask=ask, command=lambda start: [sys.executable, "-c", code, str(tmp_path / "log"), start], **kw)


def test_bytes_and_sizes_go_through_unchanged(tmp_path):
    async def go():
        viewer = Viewer(make(tmp_path))
        await viewer.until(lambda: b"<100x30>" in viewer.shown)
        everything = bytes(range(256)).replace(b"q", b"")
        viewer.type(everything)
        await viewer.until(lambda: everything in viewer.shown)
        viewer.tell({"type": "size", "cols": 120, "rows": 40})
        await viewer.until(lambda: b"<120x40>" in viewer.shown)
        for nonsense in ('{"type":"size"}', "[1]", "{", '{"type":"size","cols":"x","rows":1}', '{"type":"here"}'):
            viewer.inbox.put_nowait({"type": "websocket.receive", "text": nonsense})
        viewer.type(b"still here")
        await viewer.until(lambda: b"still here" in viewer.shown)
        await viewer.leave()
    asyncio.run(go())


def test_a_viewer_who_leaves_says_so_to_the_session(tmp_path):
    async def go():
        gate = make(tmp_path)
        one, two = Viewer(gate), Viewer(gate, start="attach")
        await one.until(lambda: b"<" in one.shown and b"<" in two.shown)
        await one.leave()
        assert (tmp_path / "log").read_text() == "left\n" and not two.task.done()
        await two.leave()
    asyncio.run(go())


def test_a_program_that_will_not_go_is_ended(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "LEAVE_SECONDS", 0.3)

    async def go():
        viewer = Viewer(make(tmp_path, code="import time; print('up', flush=True); time.sleep(60)"))
        await viewer.until(lambda: b"up" in viewer.shown)
        await viewer.leave()
    asyncio.run(go())


def test_when_qwen_code_ends(tmp_path):
    async def go():
        viewer = Viewer(make(tmp_path))
        await viewer.until(lambda: b"<" in viewer.shown)
        viewer.type(b"q")
        await asyncio.wait_for(viewer.task, 5)
        assert viewer.said == [{"type": "ended"}] and viewer.closed == 1000
    asyncio.run(go())


@pytest.mark.parametrize("running, session, start, said", [(False, False, "new", "problem"), (True, False, "attach", "ended")])
def test_nothing_to_show(tmp_path, running, session, start, said):
    async def go():
        viewer = Viewer(make(tmp_path, running, session), start)
        await asyncio.wait_for(viewer.task, 5)
        assert [m["type"] for m in viewer.said] == [said] and viewer.closed == 1000 and viewer.shown == b""
    asyncio.run(go())


@pytest.mark.parametrize("start, path", [("rm", "/screen"), ("new", "/other")])
def test_anything_else_is_refused(tmp_path, start, path):
    async def go():
        viewer = Viewer(make(tmp_path), start, path)
        await asyncio.wait_for(viewer.task, 5)
        assert viewer.closed == 1008 and viewer.shown == b"" and viewer.said == []
    asyncio.run(go())


def test_a_program_that_is_missing(tmp_path):
    async def go():
        gate = make(tmp_path)
        gate._command = lambda start: ["/nowhere/at/all"]
        viewer = Viewer(gate)
        await asyncio.wait_for(viewer.task, 5)
        assert viewer.said[0]["type"] == "problem" and viewer.closed == 1011
    asyncio.run(go())


def test_sizes_have_limits():
    assert clamp(1, 1) == (20, 5) and clamp(9999, 9999) == (400, 200) and clamp(80, 24) == (80, 24)


def test_state_and_hold(tmp_path):
    async def go():
        hold = Hold()
        gate = ScreenGate(hold, working=lambda: True, ask=None)  # never asks the box
        async with httpx.AsyncClient(transport=httpx.ASGITransport(gate), base_url="http://x") as http:
            assert (await http.get("/state")).json() == {"working": True}
            assert (await http.post("/hold")).status_code == 204
            held = asyncio.ensure_future(hold.wait())
            await asyncio.sleep(0.02)
            assert not held.done()
            assert (await http.post("/release")).status_code == 204
            await asyncio.wait_for(held, 1)
            assert (await http.get("/anything")).status_code == 404
    asyncio.run(go())


def test_a_viewer_that_does_not_read_stops_the_reading(tmp_path):
    flood = """
import os, sys
n = 0
while True:
    n += os.write(1, b"x" * 4096)
    open(sys.argv[1], "w").write(str(n))
"""
    path = str(tmp_path / "s.sock")

    async def go():
        server = uvicorn.Server(uvicorn.Config(make(tmp_path, code=flood), uds=path, log_level="warning", ws="websockets-sansio"))
        serving = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        async with unix_connect(path, "ws://x/screen?start=new", max_queue=1, close_timeout=0.3) as viewer:
            await viewer.send('{"type":"size","cols":80,"rows":24}')
            await asyncio.sleep(1.5)
            first = int((tmp_path / "log").read_text() or 0)
            await asyncio.sleep(0.5)
            assert int((tmp_path / "log").read_text() or 0) == first < 64 * 1024 * 1024
            assert await viewer.recv()
        server.should_exit = True
        await asyncio.wait_for(serving, 10)
    asyncio.run(go())
