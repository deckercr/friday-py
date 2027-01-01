"""Serve the two ways out of Friday's box, as sockets in the one folder it can see.

A process of its own on purpose: nothing that comes out of the box is read
inside Friday's backend, and if this stops, she carries on.
"""
import asyncio
import contextlib
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import uvicorn

from gate.hold import Hold
from gate.model import ModelGate
from gate.screen import ScreenGate
from gate.web import WebGate

FOLDER = Path(os.environ.get("FRIDAY_GATE_DIR") or f"{os.environ.get('XDG_RUNTIME_DIR', '/run/user/1000')}/friday-gate")
# Not in FOLDER: the box sees that one. This is for Friday's backend.
SCREEN_FOLDER = Path(os.environ.get("FRIDAY_SCREEN_DIR") or f"{os.environ.get('XDG_RUNTIME_DIR', '/run/user/1000')}/friday-screen")
UPSTREAM = os.environ.get("FRIDAY_LLM_URL", "http://127.0.0.1:8080")
MODEL = os.environ.get("FRIDAY_LLM_MODEL", "qwen4-35b-a3b-balanced")
VOLUME = "friday-workshop"
MAX_BOX_GB = int(os.environ.get("FRIDAY_BOX_MAX_GB", "50"))
MIN_FREE_GB = 50  # what Friday herself must always have left
SIZE_CHECK_SECONDS = 60
log = logging.getLogger("gate")


def box_gb() -> float | None:
    """What the box keeps on disk, or None if that can't be told."""
    try:
        where = subprocess.run(["podman", "volume", "inspect", "-f", "{{.Mountpoint}}", VOLUME],
                               capture_output=True, text=True, timeout=30, check=True).stdout.strip()
        used = subprocess.run(["podman", "unshare", "du", "-sk", where],
                              capture_output=True, text=True, timeout=600).stdout  # files may vanish meanwhile
        return int(re.match(r"\d+", used)[0]) / 1024 / 1024
    except (OSError, subprocess.SubprocessError, TypeError):
        return None


def free_gb() -> float:
    return shutil.disk_usage(Path.home()).free / 1024 ** 3


def stop_box() -> None:
    subprocess.run(["systemctl", "--user", "stop", "friday-workshop"], timeout=120, check=True)


async def watch_size(measure=box_gb, free=free_gb, stop=stop_box, every: float = SIZE_CHECK_SECONDS) -> None:
    unknown = False
    while True:
        # The disk's free space is known at once; counting the box takes a while.
        left = await asyncio.to_thread(free)
        size = await asyncio.to_thread(measure) if left >= MIN_FREE_GB else None
        why = None
        if left < MIN_FREE_GB:
            why = f"only {left:.0f} GB is left on the disk"
        elif size is not None and size > MAX_BOX_GB:
            why = f"it takes {size:.0f} GB, more than its {MAX_BOX_GB} GB"
        elif size is None and not unknown:
            log.warning("can't tell how much Friday's box keeps on disk")
        unknown = size is None and why is None
        if why:
            log.error("stopping Friday's box: %s", why)
            try:
                await asyncio.to_thread(stop)
            except (OSError, subprocess.SubprocessError) as exc:
                log.error("couldn't stop it: %r", exc)
        await asyncio.sleep(every)


def fresh_socket(name: str, folder: Path = FOLDER) -> Path:
    path = folder / name
    path.unlink(missing_ok=True)
    return path


class _Second(uvicorn.Server):
    """The first server listens for the signal to stop; this one is told."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    FOLDER.mkdir(parents=True, exist_ok=True)
    # The box's user is nobody the host knows, so the sockets are open to all;
    # the runtime folder above this one lets no other user of the host in.
    FOLDER.chmod(0o755)
    web = await WebGate().serve(fresh_socket("web.sock"))
    (FOLDER / "web.sock").chmod(0o666)
    hold = Hold()
    model = ModelGate(UPSTREAM, MODEL, hold=hold)
    server = uvicorn.Server(uvicorn.Config(model, uds=str(fresh_socket("model.sock")),
                                           log_level="warning", access_log=False))  # uvicorn opens it to all itself
    SCREEN_FOLDER.mkdir(parents=True, exist_ok=True)
    SCREEN_FOLDER.chmod(0o700)
    screen = _Second(uvicorn.Config(ScreenGate(hold, model.working, model.idle), uds=str(fresh_socket("screen.sock", SCREEN_FOLDER)),
                                    log_level="warning", access_log=False, ws="websockets-sansio", ws_max_size=1024 * 1024))
    showing = asyncio.ensure_future(screen.serve())
    size = asyncio.ensure_future(watch_size())
    log.info("the gate is open in %s", FOLDER)
    try:
        await server.serve()
    finally:
        screen.should_exit = screen.force_exit = True
        await asyncio.gather(showing, return_exceptions=True)
        size.cancel()
        web.close()


if __name__ == "__main__":
    asyncio.run(main())
