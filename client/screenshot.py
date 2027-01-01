"""One picture of the screen the mouse is on, taken when Mindforge asks for it
because the user asked her to look. It is a file only for a moment, in the
session's own folder in memory, and never on the disk."""
import io
import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from PIL import Image

TAKE_SECONDS = 5
MOST_AS_PNG = 1_000_000  # bytes; the way to Mindforge carries less than that in a second
MOST_AS_JPEG = 3_000_000  # what the way carries in the time she waits
_PNG = b"\x89PNG\r\n\x1a\n"
_IS_LOCKED = ["busctl", "--user", "call", "org.freedesktop.ScreenSaver", "/ScreenSaver", "org.freedesktop.ScreenSaver", "GetActive"]


class NoScreenshot(Exception):
    """There is none; the text is for the log."""


def _unlocked(run: Callable) -> bool:
    """Only when the laptop plainly says so."""
    try:
        said = run(_IS_LOCKED, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return False
    return said.returncode == 0 and said.stdout.strip() == "b false"


def _light(png: bytes) -> bytes:
    """Small enough to send: as it is, or as a JPEG in which small print stays sharp."""
    if png[:8] != _PNG:
        raise NoScreenshot("what Spectacle left is no picture")
    if len(png) <= MOST_AS_PNG:
        return png
    try:
        with Image.open(io.BytesIO(png), formats=["PNG"]) as opened:
            picture = opened.convert("RGB")
        for quality in (90, 75, 60, 60, 60, 60):
            out = io.BytesIO()
            picture.save(out, "JPEG", quality=quality, subsampling=0)
            if out.tell() <= MOST_AS_JPEG:
                return out.getvalue()
            if quality == 60:
                picture = picture.resize((picture.width // 2, picture.height // 2))
    except Exception as exc:  # noqa: BLE001 - Pillow has many ways to say it
        raise NoScreenshot(f"the picture is broken ({exc})") from None
    raise NoScreenshot("the picture is too big to send")


def take(run: Callable = subprocess.run, folder: Path | None = None) -> bytes:
    """The screen as a PNG or JPEG, or NoScreenshot. folder: where the file is for that moment."""
    memory = folder or os.environ.get("XDG_RUNTIME_DIR")
    if not memory:
        raise NoScreenshot("there is no folder in memory for it")
    if not _unlocked(run):
        raise NoScreenshot("the laptop is locked, or doesn't say")
    try:
        with tempfile.TemporaryDirectory(prefix="friday-screen-", dir=memory) as own:
            shot = Path(own) / "screen.png"
            # -i: an open Spectacle window would take it over, and save it only after this has returned.
            run(["spectacle", "-b", "-n", "-m", "-i", "-o", str(shot)], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=TAKE_SECONDS)
            png = shot.read_bytes()
    except (OSError, subprocess.SubprocessError) as exc:
        raise NoScreenshot(f"Spectacle took none ({exc})") from None
    return _light(png)
