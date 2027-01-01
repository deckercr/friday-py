"""A picture somebody gives her is never used as it came: a separate, locked-down
process (picture_worker.py) redraws its pixels, and only that copy is kept,
shown and sent to the model."""
import logging
import os
import selectors
import signal
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.picture_worker import WHERE

logger = logging.getLogger(__name__)

WORKER_FILE = Path(__file__).with_name("picture_worker.py")
WORKER = [sys.executable, "-I", str(WORKER_FILE)]
MAX_SIDE = 1600
MAX_ANSWER = 50_000_000  # bytes; a redrawn picture has a few million
# What her picture reader takes without shrinking it again (measured 2026-12-30:
# one token per 32x32 pixels, at most 1024 of them).
SEEN_PIXELS = 1024 * 1024

NO_PICTURE_TEXT = "I can't open that as a picture."
TOO_BIG_TEXT = "That picture is too big for me to open."
TOO_SLOW_TEXT = "That picture took too long to open."
NOT_SAFE_TEXT = "I can't open pictures safely right now."

# The worker's exit codes.
_TOO_BIG, _NOT_LOCKED = 3, 4
_PNG = b"\x89PNG\r\n\x1a\n"


class NotAPicture(ValueError):
    """It can't be opened; the text is shown to the user."""


@dataclass(frozen=True)
class CleanPicture:
    png: bytes
    width: int
    height: int
    closer: tuple[tuple[str, bytes], ...] = ()  # of a screen: where each close-up is, and its PNG


def run_worker(command: list[str], data: bytes, timeout_s: float, most: int = MAX_ANSWER) -> subprocess.CompletedProcess:
    """Run it with nothing of ours in its environment; killed at the timeout, and
    once it answers with more than `most` bytes."""
    end, left, answer = time.monotonic() + timeout_s, memoryview(data), bytearray()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, env={}, cwd="/",
                          start_new_session=True) as worker, selectors.DefaultSelector() as ready:
        # One thread and never a wait beyond the deadline, whoever still holds the other ends.
        os.set_blocking(worker.stdin.fileno(), False)
        ready.register(worker.stdin, selectors.EVENT_WRITE)
        ready.register(worker.stdout, selectors.EVENT_READ)
        try:
            reading = True
            while reading:
                if (wait := end - time.monotonic()) <= 0:
                    raise subprocess.TimeoutExpired(command, timeout_s)
                for key, _ in ready.select(wait):
                    if key.fileobj is worker.stdout:
                        piece = os.read(key.fd, 1 << 20)
                        answer += piece
                        reading = bool(piece) and len(answer) <= most
                        continue
                    try:
                        left = left[os.write(key.fd, left[:1 << 16]):]
                    except BlockingIOError:
                        continue
                    except OSError:
                        left = left[:0]  # it stopped reading
                    if not left:
                        ready.unregister(worker.stdin)
                        worker.stdin.close()
            if len(answer) > most:
                worker.kill()
            code = worker.wait(max(0.0, end - time.monotonic()))
        finally:
            worker.kill()
            try:
                os.killpg(worker.pid, signal.SIGKILL)  # and what it started
            except OSError:
                pass  # nothing is left of it
    return subprocess.CompletedProcess(command, code, bytes(answer), b"")


def _redrawn(command: list[str], data: bytes, timeout_s: float) -> bytes:
    """The worker's answer. NotAPicture if it has none."""
    try:
        done = run_worker(command, data, timeout_s)
    except subprocess.TimeoutExpired:
        logger.warning("a picture took more than %.1f s to open", timeout_s)
        raise NotAPicture(TOO_SLOW_TEXT) from None
    if done.returncode == _NOT_LOCKED:
        logger.error("pictures can't be opened: the reader can't be shut off from the network")
        raise NotAPicture(NOT_SAFE_TEXT)
    if done.returncode == _TOO_BIG:
        raise NotAPicture(TOO_BIG_TEXT)
    if done.returncode != 0:
        raise NotAPicture(NO_PICTURE_TEXT)
    return done.stdout


def clean_picture(data: bytes, timeout_s: float = 10.0) -> CleanPicture:
    """The picture redrawn: upright, on white, small enough to be seen whole,
    nothing in it but pixels. NotAPicture if it can't be."""
    answer = _redrawn(WORKER, data, timeout_s)
    if answer[8:16] != _PNG:
        raise NotAPicture(NO_PICTURE_TEXT)
    width, height = struct.unpack("<II", answer[:8])
    return CleanPicture(answer[8:], width, height)


def clean_screen(data: bytes, timeout_s: float = 10.0) -> CleanPicture:
    """The same for a screenshot, with close-ups: seen whole, its small print is
    too small to read, and she makes it up (measured 2027-01-01)."""
    answer = _redrawn([*WORKER, "screen"], data, timeout_s)
    found, at = [], 8
    where = WHERE.get(struct.unpack("<II", answer[:8])) if len(answer) >= 8 else None
    if where is None:
        raise NotAPicture(NO_PICTURE_TEXT)
    for _ in range(1 + len(where)):
        if len(answer) < at + 12:
            raise NotAPicture(NO_PICTURE_TEXT)
        width, height, length = struct.unpack("<III", answer[at:at + 12])
        png = answer[at + 12:at + 12 + length]
        if len(png) != length or png[:8] != _PNG:
            raise NotAPicture(NO_PICTURE_TEXT)
        found.append((width, height, png))
        at += 12 + length
    if at != len(answer):
        raise NotAPicture(NO_PICTURE_TEXT)
    (width, height, whole), *closer = found
    return CleanPicture(whole, width, height, tuple(zip(where, (png for _, _, png in closer))))
