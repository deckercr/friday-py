import asyncio
import json

import httpx
import pytest

from gate import model
from gate.hold import Hold
from gate.model import ModelGate


class Strata(httpx.AsyncBaseTransport):
    """Answers in two pieces, the second one when it is told to."""

    def __init__(self):
        self.asked, self.running, self.most, self.stopped = [], 0, 0, 0
        self.go = asyncio.Event()

    async def handle_async_request(self, request):
        self.asked.append((request.method, request.url.path, await request.aread()))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=self.Pieces(self))

    class Pieces(httpx.AsyncByteStream):
        def __init__(self, strata):
            self.strata = strata

        async def __aiter__(self):
            s = self.strata
            s.running += 1
            s.most = max(s.most, s.running)
            try:
                yield b"data: one\n\n"
                await s.go.wait()
                yield b"data: two\n\n"
            except (GeneratorExit, asyncio.CancelledError):
                s.stopped += 1
                raise
            finally:
                s.running -= 1


class Call:
    def __init__(self, gate, method="POST", path="/v1/chat/completions", body=b"{}"):
        self.sent, self.inbox = [], asyncio.Queue()
        self.inbox.put_nowait({"type": "http.request", "body": body, "more_body": False})
        scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "headers": []}
        self.task = asyncio.ensure_future(gate(scope, self.inbox.get, self._send))

    async def _send(self, message):
        self.sent.append(message)

    def leave(self):
        self.inbox.put_nowait({"type": "http.disconnect"})

    @property
    def status(self):
        return self.sent[0]["status"] if self.sent else None

    @property
    def body(self):
        return b"".join(m.get("body", b"") for m in self.sent[1:])


async def settle():
    for _ in range(30):
        await asyncio.sleep(0)


def run(test):
    async def go():
        strata = Strata()
        await asyncio.wait_for(test(strata, ModelGate("http://strata", "qwen", transport=strata)), 5)
    asyncio.run(go())


def test_an_answer_is_passed_on_as_it_is_written():
    async def test(strata, gate):
        call = Call(gate, body=json.dumps({"model": "mine", "n": 4, "messages": [], "stream": True}).encode())
        await settle()
        assert call.status == 200 and call.body == b"data: one\n\n"
        strata.go.set()
        await call.task
        assert call.body == b"data: one\n\ndata: two\n\n"
        assert json.loads(strata.asked[0][2]) == {"model": "qwen", "messages": [], "stream": True}
    run(test)


def test_the_box_has_one_place_and_the_rest_wait():
    async def test(strata, gate):
        first, second = Call(gate), Call(gate)
        await settle()
        assert len(strata.asked) == 1 and second.sent == []
        strata.go.set()
        await asyncio.gather(first.task, second.task)
        assert strata.most == 1 and second.status == 200
    run(test)


def test_asking_for_the_models_never_waits():
    async def test(strata, gate):
        Call(gate)
        await settle()
        models = Call(gate, "GET", "/v1/models")
        await settle()
        assert models.status == 200
        strata.go.set()
        await settle()
    run(test)


@pytest.mark.parametrize("waiting", [False, True])
def test_leaving_stops_the_request_and_frees_the_place(waiting):
    async def test(strata, gate):
        first, second = Call(gate), Call(gate)
        await settle()
        leaver, other = (second, first) if waiting else (first, second)
        leaver.leave()
        await leaver.task
        await settle()
        assert strata.stopped == (0 if waiting else 1)
        strata.go.set()
        await other.task
        assert other.status == 200 and len(strata.asked) == (1 if waiting else 2)
        await Call(gate).task
    run(test)


@pytest.mark.parametrize("method, path", [
    ("GET", "/"), ("POST", "/v1/models"), ("GET", "/v1/chat/completions"), ("POST", "/v1/../admin"),
    ("POST", "/v1/%2e%2e/admin"), ("POST", "/v1/chat/completions/"), ("DELETE", "/v1/models"), ("POST", "/v1/chat%2Fcompletions")])
def test_nothing_else_goes_through(method, path):
    async def test(strata, gate):
        call = Call(gate, method, path)
        await call.task
        assert call.status == 403 and strata.asked == []
    run(test)


@pytest.mark.parametrize("body", [b"", b"not json", b"[]", b'"x"', b"[" * 100_000, b"{" + b" " * 9 * 1024 * 1024 + b"}"])
def test_a_body_that_is_no_chat_request(body):
    async def test(strata, gate):
        call = Call(gate, body=body)
        await call.task
        assert call.status == 400 and strata.asked == []
    run(test)


def test_strata_down_is_said_and_frees_the_place():
    def down(request):
        raise httpx.ConnectError("down")

    async def go():
        gate = ModelGate("http://strata", "qwen", transport=httpx.MockTransport(down))
        for _ in range(3):
            call = Call(gate)
            await asyncio.wait_for(call.task, 5)
            assert call.status == 503
    asyncio.run(go())


def test_the_size_limit_is_generous_enough_for_a_full_context():
    assert model.MAX_BODY_BYTES > 262144 * 5 * 2


def test_only_so_many_wait_with_their_request_in_memory(monkeypatch):
    monkeypatch.setattr(model, "MAX_AT_ONCE", 3)

    async def go(strata, gate):
        calls = [Call(gate) for _ in range(5)]
        await settle()
        assert [c.status for c in calls] == [200, None, None, 503, 503]
        strata.go.set()
        await asyncio.gather(*(c.task for c in calls))
        assert [c.status for c in calls[:3]] == [200] * 3
        late = Call(gate)
        await late.task
        assert late.status == 200
    run(go)


def test_a_held_request_waits_and_then_goes_on():
    async def go():
        strata, hold = Strata(), Hold()
        gate = ModelGate("http://strata", "m", transport=strata, hold=hold)
        strata.go.set()
        assert not gate.working()
        hold.hold()
        call, listing = Call(gate), Call(gate, "GET", "/v1/models", b"")
        await listing.task  # asking which model there is never waits
        await asyncio.sleep(0.05)
        assert call.status is None and [path for _, path, _ in strata.asked] == ["/v1/models"] and gate.working()
        hold.release()
        await asyncio.wait_for(call.task, 2)
        assert call.status == 200 and not gate.working()
    asyncio.run(go())


def test_leaving_while_held_frees_the_place():
    async def go():
        strata, hold = Strata(), Hold()
        gate = ModelGate("http://strata", "m", transport=strata, hold=hold)
        strata.go.set()
        hold.hold()
        first, second = Call(gate), Call(gate)
        await asyncio.sleep(0.05)
        first.leave()
        await asyncio.wait_for(first.task, 2)
        hold.release()
        await asyncio.wait_for(second.task, 2)
        assert second.status == 200 and len(strata.asked) == 1 and not gate.working()
    asyncio.run(go())
