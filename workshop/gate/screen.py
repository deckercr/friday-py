"""Qwen Code's screen, for Friday's window: bytes from a terminal in the box, and
what is typed back. Served on a socket the box can't see.

The session itself lives in tmux inside the box. What runs here only looks at
it, so a viewer, the backend or this gate can go away without ending any work.
"""
import asyncio
import contextlib
import fcntl
import json
import logging
import os
import struct
import termios
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs

from gate.hold import Hold

WORKSHOP = Path(__file__).resolve().parents[2] / "deploy" / "mindforge" / "workshop" / "workshop"
BOX = "friday-workshop"
STARTS = ("attach", "new", "continue")
LEAVE = b"\x1b[9999~"  # tmux.conf: this viewer goes, the session stays
LEAVE_SECONDS = 3.0
SIZE_SECONDS = 5.0     # how long to wait for the viewer's first size
READ_BYTES = 65536
log = logging.getLogger("gate")


async def ask_box() -> dict:
    """Is the box running, and is there a Qwen Code session in it?"""
    try:
        process = await asyncio.create_subprocess_exec(
            "podman", "exec", BOX, "/opt/friday/session.sh", "there",
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    except OSError:
        return {"running": False, "session": False}
    try:
        code = await asyncio.wait_for(process.wait(), 10)
    except TimeoutError:
        process.kill()
        await process.wait()
        code = None
    # 0: there is one. 3: none. 4: her copy of the code is still being fetched.
    return {"running": code in (0, 3, 4), "session": code == 0}


def view(start: str) -> list[str]:
    return [str(WORKSHOP), "session", start]


def clamp(cols, rows) -> tuple[int, int]:
    return min(max(int(cols), 20), 400), min(max(int(rows), 5), 200)


class Terminal:
    """A program with a terminal of its own."""

    def __init__(self, master: int, process):
        self._master, self._process = master, process

    @classmethod
    async def start(cls, command: list[str], size: tuple[int, int]) -> "Terminal":
        master, slave = os.openpty()
        try:
            os.set_blocking(master, False)
            process = await asyncio.create_subprocess_exec(
                *command, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,
                env={**os.environ, "TERM": "xterm-256color"},
                preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
        except BaseException:
            os.close(master)
            raise
        finally:
            os.close(slave)
        terminal = cls(master, process)
        terminal.resize(size)
        return terminal

    def resize(self, size: tuple[int, int]) -> None:
        cols, rows = size
        fcntl.ioctl(self._master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    async def _ready(self, add, remove) -> None:
        loop, ready = asyncio.get_running_loop(), asyncio.Event()
        add(loop)(self._master, ready.set)
        try:
            await ready.wait()
        finally:
            remove(loop)(self._master)

    async def read(self) -> bytes:
        """What it shows next; empty once it has ended."""
        while True:
            try:
                return os.read(self._master, READ_BYTES)
            except BlockingIOError:
                await self._ready(lambda loop: loop.add_reader, lambda loop: loop.remove_reader)
            except OSError:  # Linux says it this way when the other end is closed
                return b""

    async def write(self, data: bytes) -> None:
        while data:
            try:
                data = data[os.write(self._master, data):]
            except BlockingIOError:
                await self._ready(lambda loop: loop.add_writer, lambda loop: loop.remove_writer)
            except OSError:
                return

    async def close(self) -> None:
        """Ask the viewer to go, and make it if it doesn't."""
        async def leave():
            await self.write(LEAVE)
            while await self.read():
                pass
            await self._process.wait()
        try:
            await asyncio.wait_for(leave(), LEAVE_SECONDS)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()
            await self._process.wait()
        finally:
            os.close(self._master)


class ScreenGate:
    def __init__(self, hold: Hold, working: Callable[[], bool] = lambda: False, ask=ask_box, command=view):
        self._hold, self._working, self._ask, self._command = hold, working, ask, command

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = (await receive())["type"]
                await send({"type": f"{event}.complete"})
                if event == "lifespan.shutdown":
                    return
        if scope["type"] == "websocket":
            await self._screen(scope, receive, send)
            return
        what = (scope["method"], scope["path"])
        status, body = 204, b""
        if what == ("GET", "/state"):
            status, body = 200, json.dumps({"working": self._working()}).encode()
        elif what == ("POST", "/hold"):
            self._hold.hold()
        elif what == ("POST", "/release"):
            self._hold.release()
        else:
            status = 404
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def _screen(self, scope, receive, send) -> None:
        await receive()  # websocket.connect
        start = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("start", ["attach"])[0]
        if scope["path"] != "/screen" or start not in STARTS:
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({"type": "websocket.accept"})

        async def say(message: dict) -> None:
            await send({"type": "websocket.send", "text": json.dumps(message)})

        state = await self._ask()
        if not state["running"]:
            await say({"type": "problem", "text": "Friday's box isn't running."})
        elif start == "attach" and not state["session"]:
            await say({"type": "ended"})
        else:
            await self._show(start, receive, send, say)
            return
        await send({"type": "websocket.close", "code": 1000})

    async def _show(self, start: str, receive, send, say) -> None:
        size = (80, 24)
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(SIZE_SECONDS):
                while True:
                    message = await receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    if (told := _size(message)) is not None:
                        size = told
                        break
        try:
            terminal = await Terminal.start(self._command(start), size)
        except OSError as exc:
            log.warning("couldn't open Qwen Code's screen: %r", exc)
            await say({"type": "problem", "text": "Qwen Code's screen couldn't be opened."})
            await send({"type": "websocket.close", "code": 1011})
            return

        async def show() -> None:
            # One piece at a time: a slow viewer slows the reading, nothing piles up here.
            while piece := await terminal.read():
                await send({"type": "websocket.send", "bytes": piece})

        async def listen() -> None:
            while (message := await receive())["type"] != "websocket.disconnect":
                if message.get("bytes"):
                    await terminal.write(message["bytes"])
                elif (told := _size(message)) is not None:
                    terminal.resize(told)

        showing, listening = asyncio.ensure_future(show()), asyncio.ensure_future(listen())
        try:
            await asyncio.wait({showing, listening}, return_when=asyncio.FIRST_COMPLETED)
            over = showing.done() and showing.exception() is None and not listening.done()
        finally:
            for task in (showing, listening):
                task.cancel()
            await asyncio.gather(showing, listening, return_exceptions=True)
            await asyncio.shield(terminal.close())
        if over:
            await say({"type": "ended"})
            await send({"type": "websocket.close", "code": 1000})


def _size(message: dict) -> tuple[int, int] | None:
    try:
        told = json.loads(message.get("text") or "null")
        return clamp(told["cols"], told["rows"]) if told["type"] == "size" else None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
