"""The box's way to the model: chat requests, one at a time, and nothing else.

Strata answers two requests at once. Letting the box have only one of them
keeps the other free for Friday, so she can always start answering.

Asked to think, the model still decides for itself, and after a few replies
without a thought it copies those and never thinks again. So a reply that
starts without one is stopped at its first word and asked for again.
"""
import asyncio
import json
import logging
import time

import httpx

from gate.hold import Hold

MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_AT_ONCE = 8  # one is answered, the rest wait with their whole request in memory
THINK_TRIES = 3  # the first, and then with the reminder
# Only in the request that goes out: the box's own conversation never holds it.
# A made-up thought in the earlier replies instead is copied word for word.
REMINDER = {"role": "user", "content": (
    "[Reminder, not a new request: reason it through before you go on. What have you shown so far, what might prove it "
    "wrong, and what is the best next step? Then carry on with the job.]")}
log = logging.getLogger("gate")


def _thinks(lines: list[bytes]) -> bool | None:
    """Do these lines of a streamed reply's start open with a thought? None: too early to tell."""
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        try:
            choice = json.loads(line[5:])["choices"][0]
            delta = choice.get("delta") or {}
            if (delta.get("reasoning_content") or "").strip():
                return True
            if (delta.get("content") or "").strip() or delta.get("tool_calls") or choice.get("finish_reason"):
                return False
        except (ValueError, LookupError, TypeError, AttributeError):
            if line[5:].strip() == b"[DONE]":
                return False
    return None


class _Gone(Exception):
    """The box stopped waiting for the answer."""


def _problem(status: int, text: str) -> tuple[int, bytes]:
    return status, json.dumps({"error": {"message": text, "type": "gate"}}).encode()


class ModelGate:
    def __init__(self, upstream: str, model: str, places: int = 1, transport: httpx.AsyncBaseTransport | None = None,
                 hold: Hold | None = None, clock=time.monotonic):
        self._hold = hold or Hold()
        self._chats = 0
        self._clock = clock
        self._asked_at = clock()  # when the last chat request ended
        self._model = model
        self._places = asyncio.Semaphore(places)
        self._inside = 0
        # Reading a very long prompt takes minutes before the first word.
        self._http = httpx.AsyncClient(base_url=upstream, transport=transport, trust_env=False,
                                       timeout=httpx.Timeout(900, connect=10))

    def working(self) -> bool:
        """Is a chat request of the box waiting or being answered?"""
        return self._chats > 0

    def idle(self) -> float:
        """For how many seconds the box has asked the model nothing."""
        return 0.0 if self.working() else self._clock() - self._asked_at

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = (await receive())["type"]
                await send({"type": f"{event}.complete"})
                if event == "lifespan.shutdown":
                    await self._http.aclose()
                    return
        if scope["type"] != "http":
            return
        if self._inside >= MAX_AT_ONCE:
            await self._answer(send, *_problem(503, "Too many requests are waiting for the model"))
            return
        self._inside += 1
        try:
            await self._serve(scope, receive, send)
        finally:
            self._inside -= 1

    async def _serve(self, scope, receive, send) -> None:
        # raw_path: "/v1/../x" and "/v1/%2e%2e/x" are not on the list as sent.
        path = scope.get("raw_path", scope["path"].encode()).decode("latin-1")
        body = b""
        if (scope["method"], path) == ("POST", "/v1/chat/completions"):
            try:
                body = self._checked(await self._read(receive))
            except _Gone:
                return
            except ValueError as exc:
                await self._answer(send, *_problem(400, str(exc)))
                return
        elif (scope["method"], path) != ("GET", "/v1/models"):
            await self._answer(send, *_problem(403, "Only chat requests go through"))
            return
        work = asyncio.ensure_future(self._forward(scope["method"], path, body, send))
        gone = asyncio.ensure_future(self._until_gone(receive))
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (work, gone):
                task.cancel()  # a cancelled request also stops at Strata
            results = await asyncio.gather(work, gone, return_exceptions=True)
        if isinstance(results[0], Exception):
            raise results[0]

    @staticmethod
    async def _read(receive) -> bytes:
        pieces, size = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                raise _Gone
            pieces.append(message.get("body", b""))
            size += len(pieces[-1])
            if size > MAX_BODY_BYTES:
                raise ValueError("The request is too big")
            if not message.get("more_body"):
                return b"".join(pieces)

    def _checked(self, raw: bytes) -> bytes:
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise ValueError("The request isn't JSON") from None
        if not isinstance(body, dict):
            raise ValueError("The request isn't a chat request")
        body["model"] = self._model
        body.pop("n", None)  # several answers at once would take more than one place
        return json.dumps(body).encode()

    @staticmethod
    def _tries(body: bytes) -> list[bytes]:
        """What to send, and what to send instead when the reply skips its thought."""
        asked = json.loads(body) if body else {}
        kwargs = asked.get("chat_template_kwargs")
        if not (asked.get("stream") is True and isinstance(kwargs, dict) and kwargs.get("enable_thinking") is True
                and isinstance(asked.get("messages"), list)):
            return [body]
        again = json.dumps({**asked, "messages": [*asked["messages"], REMINDER]}).encode()
        return [body] + [again] * (THINK_TRIES - 1)

    @staticmethod
    async def _until_gone(receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    async def _forward(self, method: str, path: str, body: bytes, send) -> None:
        started = False
        if method == "GET":
            place = _NoPlace()
        else:
            place = self._places
            self._chats += 1
        try:
            async with place:
                tries = self._tries(body)
                for n, request in enumerate(tries, 1):
                    if method != "GET":
                        await self._hold.wait()  # while the user talks to Friday
                    async with self._http.stream(method, path, content=request or None,
                                                 headers={"content-type": "application/json"}) as answer:
                        if not started:
                            await send({"type": "http.response.start", "status": answer.status_code, "headers": [
                                (b"content-type", answer.headers.get("content-type", "application/json").encode("latin-1"))]})
                            started = True
                        elif answer.status_code != 200:
                            raise httpx.HTTPError(f"asking again got {answer.status_code}")
                        held, rest, thinks = b"", b"", None if len(tries) > 1 and answer.status_code == 200 else True
                        async for piece in answer.aiter_bytes():
                            if thinks is None:
                                held += piece
                                *lines, rest = (rest + piece).split(b"\n")  # the last may be half a line
                                thinks = _thinks(lines)
                                if thinks is None:
                                    continue
                                if not thinks and n < len(tries):
                                    break
                                piece, held = held, b""
                                log.info("the box's reply %s, try %d", "thinks" if thinks else "came without a thought", n)
                            await send({"type": "http.response.body", "body": piece, "more_body": True})
                        if thinks is False and n < len(tries):
                            continue  # leaving the stream stops it at Strata
                        await send({"type": "http.response.body", "body": held})
                        break
        except httpx.HTTPError as exc:
            log.warning("the model didn't answer the box: %r", exc)
            if started:
                raise  # cut short: the box must not take half an answer for a whole one
            await self._answer(send, *_problem(503, "The model isn't answering"))
        finally:
            if method != "GET":
                self._chats -= 1
                self._asked_at = self._clock()

    @staticmethod
    async def _answer(send, status: int, body: bytes) -> None:
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _NoPlace:
    """Asking which model there is costs nothing, so it doesn't queue."""
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False
