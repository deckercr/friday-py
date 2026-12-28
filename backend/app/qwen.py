"""The way to Qwen Code's screen in Friday's box, and holding the box back while
the user talks to her. Both go through the gate's socket (workshop/gate): what
comes out of the box is passed on here, never read. Without the gate, Friday
carries on and the window says the box isn't running."""
import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import unix_connect
from websockets.exceptions import WebSocketException

SOCKET = Path(os.environ.get("FRIDAY_SCREEN_DIR")
              or f"{os.environ.get('XDG_RUNTIME_DIR', f'/run/user/{os.getuid()}')}/friday-screen") / "screen.sock"
STARTS = ("attach", "new", "continue")
# The page says it is there every 20 s. The key is checked on what arrives, so
# without this a removed device could go on watching.
QUIET_SECONDS = 60.0
NOT_RUNNING = "Friday's box isn't running on Mindforge."
logger = logging.getLogger(__name__)


class HoldBox:
    """Holds back the box's next model request while a live turn runs, and a
    little longer, so a follow-up finds the model free too. A thread of its own
    does the asking: a turn never waits for it or hears of its errors."""

    RENEW_SECONDS = 10.0   # the gate lets go by itself after 30
    AFTER_SECONDS = 5.0
    HEARD_SECONDS = 30.0   # from the user's first word; the turn itself takes over

    def __init__(self, socket: Path = SOCKET, post=None, clock=time.monotonic):
        self._post = post or self._ask_gate
        self._http = None if post else httpx.Client(transport=httpx.HTTPTransport(uds=str(socket)), base_url="http://gate", timeout=2)
        self._clock = clock
        self._turns = 0
        self._until = 0.0
        self._changed = threading.Condition()
        self._failed = False
        self._thread: threading.Thread | None = None

    def heard(self) -> None:
        with self._changed:
            self._until = max(self._until, self._clock() + self.HEARD_SECONDS)
            self._wake()

    def start(self) -> None:
        with self._changed:
            self._turns += 1
            self._until = 0.0  # the turn holds the box now; only words heard from here on count
            self._wake()

    def stop(self) -> None:
        with self._changed:
            self._turns -= 1
            self._until = max(self._until, self._clock() + self.AFTER_SECONDS)
            self._wake()

    def _wake(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True, name="friday-hold-box")
            self._thread.start()
        self._changed.notify()

    def _left(self) -> float:
        return self.RENEW_SECONDS if self._turns > 0 else min(self._until - self._clock(), self.RENEW_SECONDS)

    def _run(self) -> None:
        asked = None  # when the gate was last told to hold
        while True:
            with self._changed:
                while (left := self._left()) <= 0 and asked is None:
                    self._changed.wait()
                if left > 0 and asked is not None and (due := asked + self.RENEW_SECONDS - self._clock()) > 0:
                    self._changed.wait(min(left, due))
                    continue
            asked = self._clock() if left > 0 else None
            self._tell("hold" if left > 0 else "release")

    def _tell(self, what: str) -> None:
        try:
            self._post(what)
            self._failed = False
        except Exception as exc:  # noqa: BLE001 - only a courtesy to her next answer
            if not self._failed:
                logger.info("the box can't be held back (%r)", exc)
            self._failed = True

    def _ask_gate(self, what: str) -> None:
        self._http.post(f"/{what}").raise_for_status()


def qwen_router(socket: Path = SOCKET, work=None) -> APIRouter:
    router = APIRouter()

    @router.get("/api/qwen/state")
    async def state() -> dict:
        ended = work.ended() if work is not None else None
        return {"working": await working(), **({"ended": ended} if ended else {})}

    async def working() -> bool:
        try:
            async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(socket)), base_url="http://gate", timeout=2) as http:
                return (await http.get("/state")).raise_for_status().json()["working"] is True
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
            return False

    @router.websocket("/api/qwen/screen")
    async def screen(websocket: WebSocket, start: str = "attach") -> None:
        # Friday's window comes through the tray, which sends no Origin. A web
        # page always does, and none may have a command line, paired or not.
        if "origin" in websocket.headers:
            await websocket.close(1008)
            return
        await websocket.accept()
        if start not in STARTS:
            await websocket.close(1008)
            return
        try:
            box = await unix_connect(str(socket), f"ws://gate/screen?start={start}", open_timeout=5,
                                     compression=None, max_queue=4)
        except (OSError, TimeoutError, WebSocketException):
            await websocket.send_text(json.dumps({"type": "problem", "text": NOT_RUNNING}))
            await websocket.close(1000)
            return

        async def to_page() -> None:
            async for piece in box:
                await (websocket.send_bytes(piece) if isinstance(piece, bytes) else websocket.send_text(piece))

        async def to_box() -> None:
            while True:
                message = await asyncio.wait_for(websocket.receive(), QUIET_SECONDS)
                if message["type"] == "websocket.disconnect":
                    return
                await box.send(message["bytes"] if message.get("bytes") is not None else message["text"])

        ways = [asyncio.ensure_future(to_page()), asyncio.ensure_future(to_box())]
        try:
            await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for way in ways:
                way.cancel()
            # Shielded: if this is itself cancelled, the gate must still hear that nobody watches.
            await asyncio.shield(asyncio.ensure_future(box.close()))
            results = await asyncio.gather(*ways, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception) and not isinstance(
                    result, (WebSocketException, WebSocketDisconnect, TimeoutError, OSError, RuntimeError)):
                logger.warning("Qwen Code's screen ended badly: %r", result)
        try:
            await websocket.close(1000)
        except (RuntimeError, WebSocketDisconnect):
            pass  # the page went first

    return router
