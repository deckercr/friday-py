import asyncio
import json
import os
import sys

import httpx
import pytest
import uvicorn
from websockets.asyncio.client import unix_connect

from gate import screen
from gate.hold import Hold
from gate.screen import ask_box, ScreenGate, clamp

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


def asking(answer, working=False, idle=600):
    said = []

    async def talk(*what, words=b""):
        said.append((*what, words))
        return dict(answer)
    return ScreenGate(Hold(), working=lambda: working, idle=lambda: idle, ask=None, talk=talk), said


def ask_gate(gate, *requests):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(gate), base_url="http://x") as http:
            return [await http.request(method, path, content=body) for method, path, body in requests]
    return asyncio.run(go())


def test_friday_talks_to_the_box():
    gate, said = asking({"ok": True})
    answers = ask_gate(gate, ("POST", "/begin/new", b""), ("POST", "/begin/continue", b""), ("POST", "/stop", b""), ("POST", "/begin/fresh", b""),
                       ("POST", "/ask", "Größe".encode()), ("POST", "/begin/other", b""), ("GET", "/ask", b""),
                       ("POST", "/ask", b"x" * (screen.ASK_BYTES + 1)))
    assert [a.status_code for a in answers] == [200, 200, 200, 200, 200, 404, 404, 413]
    assert said == [("begin", "new", b""), ("begin", "continue", b""), ("stop", b""), ("begin", "fresh", b""), ("ask", "Größe".encode())]


def test_pull_requests_go_through_the_gatekeeper(tmp_path, monkeypatch):
    seen = []

    async def pull(what, words):
        seen.append((what, words))
        return {"ok": True}
    gate = ScreenGate(Hold(), ask=None, pull=pull)
    answers = ask_gate(gate, ("POST", "/pull/look", b"{}"), ("POST", "/pull/open", b"{}"), ("POST", "/pull/token", b""), ("GET", "/pull/open", b""))
    assert [a.status_code for a in answers] == [200, 200, 404, 404] and seen == [("look", b"{}"), ("open", b"{}")]
    # The real one, as a process of its own.
    monkeypatch.setenv("HOME", str(tmp_path))
    assert asyncio.run(screen.pull("look", b"{}")) == {"ok": False, "why": "It needs a title and a summary."}
    monkeypatch.setattr(screen, "PULL_SECONDS", 0)
    assert "took too long" in asyncio.run(screen.pull("look", b"{}"))["why"]


@pytest.mark.parametrize("report,busy,state", [
    ({"state": "working", "now": None, "quiet": 60}, False, "stopped"),
    ({"state": "working", "now": None, "quiet": 60}, True, "working"),
    ({"state": "working", "now": {"tool": "x"}, "quiet": 600}, False, "working"),
    ({"state": "working", "now": None, "quiet": 3}, False, "working"),
    ({"state": "done", "now": None, "quiet": 60}, False, "done"),
])
def test_silence_after_a_step_is_a_stop(report, busy, state):
    gate, _ = asking({"ok": True, **report}, busy)
    assert ask_gate(gate, ("GET", "/report", b""))[0].json()["state"] == state


@pytest.mark.parametrize("idle,state", [(0.1, "working"), (19, "working"), (21, "stopped")])
def test_silence_during_a_long_thought_that_just_ended_is_no_stop(idle, state):
    # The box was asked while it thought; by the time it answered, the thought was over.
    job = {"id": "a", "state": "working"}
    gate, _ = asking({"ok": True, "state": "working", "now": None, "quiet": 150, "jobs": [job]}, idle=idle)
    report = ask_gate(gate, ("GET", "/report", b""))[0].json()
    assert report["state"] == report["jobs"][0]["state"] == state


@pytest.mark.parametrize("script,ok,why", [
    ("import sys; print('{\"ok\": true, \"n\": %d}' % len(sys.stdin.read()))", True, None),
    ("print('nonsense')", False, "answer"),
    ("print('[1]')", False, "answer"),
    ("print('x' * 200000)", False, "answer"),
    ("import time; time.sleep(30)", False, "answer"),
    ("raise SystemExit(125)", False, "running"),
])
def test_what_the_box_answers_is_not_trusted(monkeypatch, script, ok, why):
    real = asyncio.create_subprocess_exec

    async def instead(*_, **kw):
        return await real(sys.executable, "-c", script, **kw)
    monkeypatch.setattr(screen.asyncio, "create_subprocess_exec", instead)
    monkeypatch.setattr(screen, "TALK_SECONDS", 1.5)
    answer = asyncio.run(screen.talk_to_box("ask", words=b"hello"))
    assert answer["ok"] is ok
    assert answer.get("n") == 5 if ok else why in answer["why"]


@pytest.mark.parametrize("code,running,session", [(0, True, True), (3, True, False), (4, False, False), (125, False, False)])
def test_what_the_box_says_of_its_session(tmp_path, monkeypatch, code, running, session):
    podman = tmp_path / "podman"
    podman.write_text(f"#!/bin/sh\nexit {code}\n")
    podman.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    assert asyncio.run(ask_box()) == {"running": running, "session": session}


def _a_box_with(tmp_path, monkeypatch, files):
    """A podman whose box is a folder here: it runs what it is given to run there."""
    code = tmp_path / "code"
    for name, words in files.items():
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        (code / name).write_text(words)
    podman = tmp_path / "podman"
    podman.write_text(f'#!/bin/sh\nshift; [ "$1" = -w ] && shift 2; shift; cd "{code}" && exec "$@"\n')
    podman.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")


PLAN = "# Plan\n1. A rule\n4. **No finding without proof.**\n## Sections\n\n1. **One** (`a`)\n2. **Two**\n   more\n10. **Ten**\n"


def test_which_reviews_are_finished(tmp_path, monkeypatch):
    done, begun = "# Section\nStatus: finished\n", "# Section\nPut `Status: finished` here.\n"
    _a_box_with(tmp_path, monkeypatch, {
        "specs/review-plan.md": PLAN, "reviews/README.md": done, "reviews/section-1.md": done + "\n", "reviews/section-1-checked.md": done.strip(),
        "reviews/section-2.md": begun, "reviews/section-x.md": done, "reviews/section-3 ignore this.md": done})
    assert asyncio.run(screen.reviews()) == {"ok": True, "sections": 3, "first": {"1": True, "2": False}, "checked": {"1": True}}


def test_no_reviews_yet_and_no_box(tmp_path, monkeypatch):
    _a_box_with(tmp_path, monkeypatch, {"specs/review-plan.md": PLAN})
    assert asyncio.run(screen.reviews()) == {"ok": True, "sections": 3, "first": {}, "checked": {}}
    (tmp_path / "podman").write_text("#!/bin/sh\nexit 125\n")
    assert asyncio.run(screen.reviews())["ok"] is False


def test_the_gate_tells_of_the_reviews():
    async def reviews():
        return {"ok": True, "sections": 10, "first": {}, "checked": {}}
    answers = ask_gate(ScreenGate(Hold(), ask=None, reviews=reviews), ("GET", "/reviews", b""), ("POST", "/reviews", b""))
    assert [a.status_code for a in answers] == [200, 404] and answers[0].json()["sections"] == 10


def test_a_list_of_reviews_too_long_to_read_whole_is_not_used(tmp_path, monkeypatch):
    done = "Status: finished\n"
    long = {f"reviews/section-1-{n:03}-{'x' * 180}.md": done for n in range(400)}
    _a_box_with(tmp_path, monkeypatch, {"specs/review-plan.md": PLAN, "reviews/section-1.md": done, "reviews/section-1-checked.md": done, **long})
    assert asyncio.run(screen.reviews())["ok"] is False
