"""The box's way to the model: chat requests, one at a time, and nothing else.

Strata answers two requests at once. Letting the box have only one of them
keeps the other free for Friday, so she can always start answering.
"""
import asyncio
import json
import logging

import httpx

from gate.hold import Hold

MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_AT_ONCE = 8  # one is answered, the rest wait with their whole request in memory
log = logging.getLogger("gate")


class _Gone(Exception):
    """The box stopped waiting for the answer."""


def _problem(status: int, text: str) -> tuple[int, bytes]:
    return status, json.dumps({"error": {"message": text, "type": "gate"}}).encode()


class ModelGate:
    def __init__(self, upstream: str, model: str, places: int = 1, transport: httpx.AsyncBaseTransport | None = None,
                 hold: Hold | None = None):
        self._hold = hold or Hold()
        self._chats = 0
        self._model = model
        self._places = asyncio.Semaphore(places)
        self._inside = 0
        # Reading a very long prompt takes minutes before the first word.
        self._http = httpx.AsyncClient(base_url=upstream, transport=transport, trust_env=False,
                                       timeout=httpx.Timeout(900, connect=10))

    def working(self) -> bool:
        """Is a chat request of the box waiting or being answered?"""
        return self._chats > 0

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
                if method != "GET":
                    await self._hold.wait()  # while the user talks to Friday
                async with self._http.stream(method, path, content=body or None,
                                             headers={"content-type": "application/json"}) as answer:
                    await send({"type": "http.response.start", "status": answer.status_code, "headers": [
                        (b"content-type", answer.headers.get("content-type", "application/json").encode("latin-1"))]})
                    started = True
                    async for piece in answer.aiter_bytes():
                        await send({"type": "http.response.body", "body": piece, "more_body": True})
                    await send({"type": "http.response.body", "body": b""})
        except httpx.HTTPError as exc:
            log.warning("the model didn't answer the box: %r", exc)
            if started:
                raise  # cut short: the box must not take half an answer for a whole one
            await self._answer(send, *_problem(503, "The model isn't answering"))
        finally:
            if method != "GET":
                self._chats -= 1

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
