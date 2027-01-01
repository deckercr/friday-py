"""A picture somebody gives her is never used as it came: a separate, locked-down
process (picture_worker.py) redraws its pixels, and only that copy is kept,
shown and sent to the model."""
import logging
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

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


def run_worker(command: list[str], data: bytes, timeout_s: float, most: int = MAX_ANSWER) -> subprocess.CompletedProcess:
    """Run it with nothing of ours in its environment; killed at the timeout, and
    once it answers with more than `most` bytes."""
    late = threading.Event()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={}, cwd="/") as worker:
        def feed() -> None:
            try:
                with worker.stdin:
                    worker.stdin.write(data)
            except OSError:
                pass  # it stopped reading

        def stop() -> None:
            late.set()
            worker.kill()

        feeder, clock = threading.Thread(target=feed, daemon=True), threading.Timer(timeout_s, stop)
        feeder.start()
        clock.start()
        try:
            answer = worker.stdout.read(most + 1)
            if len(answer) > most:
                worker.kill()
            code = worker.wait()
        finally:
            clock.cancel()
            worker.kill()  # only if something went wrong here
            feeder.join()
    if late.is_set():
        raise subprocess.TimeoutExpired(command, timeout_s)
    return subprocess.CompletedProcess(command, code, answer, b"")


def clean_picture(data: bytes, timeout_s: float = 10.0) -> CleanPicture:
    """The picture redrawn: upright, on white, small enough to be seen whole,
    nothing in it but pixels. NotAPicture if it can't be."""
    try:
        done = run_worker(WORKER, data, timeout_s)
    except subprocess.TimeoutExpired:
        logger.warning("a picture took more than %.1f s to open", timeout_s)
        raise NotAPicture(TOO_SLOW_TEXT) from None
    if done.returncode == _NOT_LOCKED:
        logger.error("pictures can't be opened: the reader can't be shut off from the network")
        raise NotAPicture(NOT_SAFE_TEXT)
    if done.returncode == _TOO_BIG:
        raise NotAPicture(TOO_BIG_TEXT)
    if done.returncode != 0 or done.stdout[8:16] != _PNG:
        raise NotAPicture(NO_PICTURE_TEXT)
    width, height = struct.unpack("<II", done.stdout[:8])
    return CleanPicture(done.stdout[8:], width, height)
