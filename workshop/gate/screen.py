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
import re
import struct
import sys
import termios
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs

from gate.hold import Hold

WORKSHOP = Path(__file__).resolve().parents[2] / "deploy" / "mindforge" / "workshop" / "workshop"
BOX = "friday-workshop"
STARTS = ("attach", "new", "continue")
TALK_SECONDS = 30.0    # starting Qwen Code takes a few of them
TALK_BYTES = 64 * 1024 # the most the box may answer
ASK_BYTES = 32 * 1024  # the most that is passed on
STUCK_SECONDS = 20     # a step came back, the model isn't asked, nothing more happens
PULL_SECONDS = 140     # fetching, and on GitHub's side making the fork
LEAVE = b"\x1b[9999~"  # tmux.conf: this viewer goes, the session stays
LEAVE_SECONDS = 3.0
REVIEWS_SECONDS = 10.0
CODE = "/home/friday/friday-py"
# How many sections her review plan has, and which reports say they are finished.
REVIEWS = r"""
echo "sections $(sed -n '/^## Sections/,$p' specs/review-plan.md | grep -c '^[0-9][0-9]*\. ')"
for f in reviews/section-*.md; do
  [ -f "$f" ] || continue
  if tail -n 3 "$f" | grep -qx 'Status: finished'; then echo "$f done"; else echo "$f open"; fi
done
"""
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
    # 0: there is one. 3: none. Anything else is podman's: the box isn't there to ask.
    return {"running": code in (0, 3), "session": code == 0}


async def talk_to_box(*what: str, words: bytes = b"") -> dict:
    """Run talk.py in the box. What it answers is the box's word, nothing more."""
    try:
        process = await asyncio.create_subprocess_exec(
            "podman", "exec", "-i", BOX, "/opt/friday/talk.py", *what,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    except OSError:
        return {"ok": False, "why": "My box isn't running."}
    try:
        async with asyncio.timeout(TALK_SECONDS):
            with contextlib.suppress(OSError):
                process.stdin.write(words)
                await process.stdin.drain()
                process.stdin.close()
            told = b""
            while len(told) <= TALK_BYTES and (piece := await process.stdout.read(READ_BYTES)):
                told += piece
            if len(told) <= TALK_BYTES:
                await process.wait()
        answer = json.loads(told) if len(told) <= TALK_BYTES else None
        if isinstance(answer, dict) and isinstance(answer.get("ok"), bool):
            return answer
    except (TimeoutError, ValueError):
        pass
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    return {"ok": False, "why": "My box isn't running." if process.returncode in (125, 126, 127) else "My box didn't answer."}


async def reviews() -> dict:
    """Which reports of the review plan are finished. Only numbers and yes or no
    leave the box: its files can say anything."""
    try:
        process = await asyncio.create_subprocess_exec(
            "podman", "exec", "-w", CODE, BOX, "sh", "-c", REVIEWS,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    except OSError:
        return {"ok": False, "why": "My box isn't running."}
    try:
        async with asyncio.timeout(REVIEWS_SECONDS):
            told = b""
            while len(told) <= TALK_BYTES and (piece := await process.stdout.read(READ_BYTES)):
                told += piece
    except TimeoutError:
        told = b""
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    if len(told) > TALK_BYTES:  # half a list would name a finished pass as the next one
        return {"ok": False, "why": "My box listed more reviews than I can read."}
    lines = told.decode(errors="replace").splitlines()
    sections = next((int(m[1]) for line in lines if (m := re.fullmatch(r"sections ([0-9]{1,3})", line))), 0)
    if not sections:
        return {"ok": False, "why": "My box didn't say which reviews are done."}
    found = {"first": {}, "checked": {}}
    for line in lines:
        if m := re.fullmatch(r"reviews/section-([0-9]{1,3})(-checked)?\.md (done|open)", line):
            found["checked" if m[2] else "first"][m[1]] = m[3] == "done"
    return {"ok": True, "sections": sections, **found}


async def pull(what: str, words: bytes) -> dict:
    """The gatekeeper (pulls.py), in a process of its own: only that one ever holds her token."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "gate.pulls", what, cwd=Path(__file__).resolve().parents[1], start_new_session=True,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        told, _ = await asyncio.wait_for(process.communicate(words), PULL_SECONDS)
        return json.loads(told)
    except TimeoutError:
        return {"ok": False, "why": "The pull request took too long. Look on GitHub before trying again."}
    except ValueError:
        return {"ok": False, "why": "Something went wrong with the pull request."}
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, 9)
            await process.wait()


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
    def __init__(self, hold: Hold, working: Callable[[], bool] = lambda: False, idle: Callable[[], float] = lambda: 0.0,
                 ask=ask_box, command=view,
                 talk=talk_to_box, pull=pull, reviews=reviews):
        self._idle = idle
        self._hold, self._working, self._ask, self._command, self._talk, self._pull = hold, working, ask, command, talk, pull
        self._reviews = reviews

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
        elif what == ("GET", "/report"):
            status, body = 200, json.dumps(await self._report()).encode()
        elif what == ("GET", "/reviews"):
            status, body = 200, json.dumps(await self._reviews()).encode()
        elif what in (("POST", "/begin/new"), ("POST", "/begin/continue"), ("POST", "/begin/fresh")):
            status, body = 200, json.dumps(await self._talk("begin", scope["path"].rpartition("/")[2])).encode()
        elif what == ("POST", "/stop"):
            status, body = 200, json.dumps(await self._talk("stop")).encode()
        elif what == ("POST", "/ask"):
            words = await _body(receive)
            if words is None:
                status = 413
            else:
                status, body = 200, json.dumps(await self._talk("ask", words=words)).encode()
        elif what in (("POST", "/pull/look"), ("POST", "/pull/open")):
            words = await _body(receive)
            if words is None:
                status = 413
            else:
                status, body = 200, json.dumps(await self._pull(scope["path"].rpartition("/")[2], words)).encode()
        else:
            status = 404
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def _report(self) -> dict:
        report = await self._talk("report")
        # Stopped while a step ran, it says nothing more: only the silence shows it.
        # A long thought is silent too, and may end between that answer and this look:
        # so the model must have been left alone for as long.
        if (report.get("state") == "working" and report.get("now") is None and not self._working()
                and self._idle() > STUCK_SECONDS and isinstance(report.get("quiet"), int) and report["quiet"] > STUCK_SECONDS):
            report["state"] = "stopped"
            for job in report.get("jobs") or []:
                if job.get("state") == "working":
                    job["state"] = "stopped"
        return report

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


async def _body(receive) -> bytes | None:
    told = b""
    while True:
        message = await receive()
        told += message.get("body", b"")
        if len(told) > ASK_BYTES or message["type"] == "http.disconnect":
            return None
        if not message.get("more_body"):
            return told


def _size(message: dict) -> tuple[int, int] | None:
    try:
        told = json.loads(message.get("text") or "null")
        return clamp(told["cols"], told["rows"]) if told["type"] == "size" else None
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
