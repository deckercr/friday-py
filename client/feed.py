# client/feed.py
"""A small local WebSocket server inside the tray app. The Friday window's
page connects to it for live chat events and the recent history."""
import asyncio
import json
import threading
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from websockets.asyncio.server import serve

FEED_PORT = 8765
HISTORY_TYPES = {"user", "reply", "reply_end", "dropped", "conversation_end", "pending", "sent", "failed", "files", "warning", "all_clear"}
COMMAND_TYPES = {"say", "end_conversation", "mute", "mute_voice", "restart_audio", "set_mic", "set_speakers", "set_mic_volume", "set_speakers_volume", "settings_open",
                 "server_mode", "server_save", "server_find", "new_key"}
_QWEN_OPEN_SECONDS = 60  # a window still starting hears that the pane was asked for
_CLIENT_QUEUE_LIMIT = 1000  # a client this far behind is dropped


def origin_of(server_url: str) -> str:
    parts = urlsplit(server_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    netloc = parts.hostname.lower() + (f":{parts.port}" if parts.port else "")
    return f"{scheme}://{netloc}"


class LocalFeed:
    def __init__(self, port: int, allowed_origin: str, on_command: Callable[[dict], None], history_limit: int = 500):
        self.port = port
        self._allowed_origin = allowed_origin.lower()
        self._on_command = on_command
        self._history_limit = history_limit
        self._history: list[dict] = []
        self._qwen_asked: float | None = None
        self._state = "idle"
        self._muted = False
        self._voice: dict | None = None
        self._speaker: "dict | None" = None  # the last speaker event worth showing, for a new window
        self._mic_status: "dict | None" = None  # the latest mic_status event, for a new window
        self._server: "dict | None" = None  # the latest server event, for a new window
        self._mind: "dict | None" = None  # the lights of the last answer, for a new window
        self._clients: dict = {}  # connection -> asyncio.Queue
        self._settings_windows: set = set()  # connections whose Settings pane is shown
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        started = threading.Event()
        result = {}

        def run():
            loop = asyncio.new_event_loop()
            self._loop = loop
            try:
                loop.run_until_complete(self._main(started, result))
            except Exception as exc:  # noqa: BLE001 - e.g. the port is taken
                result.setdefault("error", exc)
                started.set()
            finally:
                loop.close()

        self._thread = threading.Thread(target=run, daemon=True, name="friday-feed")
        self._thread.start()
        started.wait(5)
        if "error" in result or "port" not in result:
            print(f"Chat feed could not start on port {self.port}: {result.get('error')!r}")
            return False
        self.port = result["port"]
        return True

    async def _main(self, started: threading.Event, result: dict) -> None:
        self._stop = asyncio.Event()
        async with serve(self._handle, "127.0.0.1", self.port) as server:
            result["port"] = server.sockets[0].getsockname()[1]
            started.set()
            await self._stop.wait()

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and self._stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3)

    @property
    def has_clients(self) -> bool:
        return bool(self._clients)  # a racy read is fine here

    @property
    def settings_open(self) -> bool:
        """True while at least one window shows its Settings pane."""
        return bool(self._settings_windows)  # a racy read is fine here

    def publish(self, event: dict) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._broadcast, event)
        except RuntimeError:
            pass

    def set_state(self, state: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._set_state, state)
        except RuntimeError:
            pass

    def set_mic(self, muted: bool) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._set_mic, bool(muted))
        except RuntimeError:
            pass

    def _origin_ok(self, connection) -> bool:
        origin = connection.request.headers.get("Origin")
        return origin is None or origin.lower() == self._allowed_origin

    def set_mic_status(self, status: dict) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._set_mic_status, {**status, "type": "mic_status"})
        except RuntimeError:
            pass

    def _set_mic_status(self, event: dict) -> None:
        self._mic_status = event
        self._broadcast(event)

    def _set_mic(self, muted: bool) -> None:
        self._muted = muted
        self._broadcast({"type": "mic", "muted": muted})

    def _set_state(self, state: str) -> None:
        self._state = state
        self._broadcast({"type": "state", "state": state})

    def _broadcast(self, event: dict) -> None:
        if event.get("type") == "speaker" and (event.get("reason") != "too_short" or event.get("name")):
            self._speaker = event  # a short turn nobody was told from leaves the last line
        if event.get("type") == "voice":
            self._voice = event
        if event.get("type") == "server":
            self._server = event
        if event.get("type") in HISTORY_TYPES:
            self._history.append(event)
            del self._history[: -self._history_limit]
        if event.get("type") == "mind":
            self._mind = {**event, "over": False}
        if event.get("type") == "reply_end" and self._mind is not None:
            self._mind = {**self._mind, "over": True}
        if event.get("type") == "qwen" and event.get("show") != "refresh":  # that one changes nothing about being asked to open
            waits = event.get("show") == "open" and not self._clients
            self._qwen_asked = time.monotonic() if waits else None
        text = json.dumps(event)
        for connection, queue in list(self._clients.items()):
            if queue.qsize() >= _CLIENT_QUEUE_LIMIT:
                self._clients.pop(connection, None)
                asyncio.ensure_future(connection.close())
            else:
                queue.put_nowait(text)

    async def _handle(self, connection) -> None:
        if not self._origin_ok(connection):
            await connection.close(1008, "origin not allowed")
            return
        queue: asyncio.Queue = asyncio.Queue()
        queue.put_nowait(json.dumps({"type": "history", "events": list(self._history)}))
        queue.put_nowait(json.dumps({"type": "state", "state": self._state}))
        queue.put_nowait(json.dumps({"type": "mic", "muted": self._muted}))
        if self._voice is not None:
            queue.put_nowait(json.dumps(self._voice))
        if self._mic_status is not None:
            queue.put_nowait(json.dumps(self._mic_status))
        if self._server is not None:
            queue.put_nowait(json.dumps(self._server))
        if self._speaker is not None:
            queue.put_nowait(json.dumps(self._speaker))
        if self._mind is not None:
            queue.put_nowait(json.dumps(self._mind))
        if self._qwen_asked is not None:
            if time.monotonic() - self._qwen_asked < _QWEN_OPEN_SECONDS:
                queue.put_nowait(json.dumps({"type": "qwen", "show": "open"}))
            self._qwen_asked = None
        self._clients[connection] = queue
        sender = asyncio.ensure_future(self._send_loop(connection, queue))
        try:
            async for message in connection:
                self._handle_message(message, connection)
        except Exception:  # noqa: BLE001 - a broken client is just dropped
            pass
        finally:
            self._clients.pop(connection, None)
            self._settings_windows.discard(connection)  # a window that goes away has closed it
            sender.cancel()

    async def _send_loop(self, connection, queue: asyncio.Queue) -> None:
        try:
            while True:
                await connection.send(await queue.get())
        except Exception:  # noqa: BLE001 - dead client: drop it
            self._clients.pop(connection, None)
            await connection.close()

    def _handle_message(self, message, connection=None) -> None:
        if isinstance(message, bytes):
            return
        try:
            parsed = json.loads(message)
        except ValueError:
            return
        if isinstance(parsed, dict) and parsed.get("type") == "settings_open":
            # Kept here, per window: only the feed knows which window said it.
            if parsed.get("on") is True:
                self._settings_windows.add(connection)
            else:
                self._settings_windows.discard(connection)
            return
        if isinstance(parsed, dict) and parsed.get("type") in COMMAND_TYPES:
            try:
                self._on_command(parsed)
            except Exception as exc:  # noqa: BLE001 - a bad command must not kill the feed
                print(f"Chat feed command failed ({exc!r})")
