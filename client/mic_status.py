"""How Friday's mic is doing, for the window's Settings tab and light.

The mic thread feeds every block in (cheap: no subprocess, no maths beyond a
zero test); a separate thread calls check() every second, which asks the echo
canceller script which mics and speakers exist.

Status, first match wins:
  no_canceller  the canceller is off or its mic node (friday-ec-source) is missing
  unplugged     the canceller's chosen mic is not among the inputs
  stalled       the mic helper is being replaced (no block since it stalled)
  silent        blocks arrive but every sample has been exactly 0 for 3 s
  working       otherwise
"""
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

SILENT_SECONDS = 3.0
LIST_TIMEOUT_SECONDS = 5
ECHO_CANCEL_SCRIPT = Path(__file__).resolve().parent.parent / "deploy/laptop/echo-cancel.sh"


def parse_list(text: "str | None"):
    """`echo-cancel.sh mics|speakers` output -> (devices, current, canceller running).
    None (the script failed) means no devices and no canceller."""
    devices, current, canceller = [], "", False
    for line in (text or "").splitlines():
        name, _, label = line.partition("\t")
        if not name:
            continue
        if name == "current":
            current = label
        elif name == "canceller":
            canceller = label == "yes"
        else:
            devices.append({"name": name, "label": label or name})
    return devices, current, canceller


def script_lister(command: str, runner=subprocess.run, script: Path = ECHO_CANCEL_SCRIPT) -> Callable[[], "str | None"]:
    """A callable that runs `echo-cancel.sh <command>` and returns its output,
    or None when it fails (e.g. the canceller is off)."""

    def run():
        result = runner(
            ["bash", str(script), command],
            capture_output=True, text=True, timeout=LIST_TIMEOUT_SECONDS, check=False,
        )
        return result.stdout if result.returncode == 0 else None

    return run


class MicStatus:
    def __init__(self, list_mics=None, list_speakers=None, clock=time.monotonic):
        self._list_mics = list_mics or script_lister("mics")
        self._list_speakers = list_speakers or script_lister("speakers")
        self._clock = clock
        # Written by the mic thread, read by the checker: single assignments only.
        self._stalled = True      # no block yet
        self._zero_since = None   # when the current run of all-zero blocks began
        self._latest = b""

    # -- mic thread

    def feed_chunk(self, chunk: bytes) -> None:
        self._latest = chunk
        self._stalled = False
        if chunk.strip(b"\x00"):
            self._zero_since = None
        elif self._zero_since is None:
            self._zero_since = self._clock()

    def on_event(self, kind: str) -> None:
        if kind == "stalled":
            self._stalled = True
            self._zero_since = None

    # -- any other thread

    def level(self) -> float:
        """RMS of the latest block, 0..1 (scaled like the speakers' level)."""
        chunk = self._latest
        if len(chunk) < 2:
            return 0.0
        samples = np.frombuffer(chunk[: len(chunk) // 2 * 2], dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(samples ** 2)) / 32768)

    @staticmethod
    def _run(lister):
        try:
            return lister()
        except Exception as exc:  # noqa: BLE001 - a broken script reads as "no canceller"
            print(f"Mic status: listing devices failed ({exc!r})")
            return None

    def check(self) -> dict:
        mics, current, canceller = parse_list(self._run(self._list_mics))
        speakers, current_speakers, _ = parse_list(self._run(self._list_speakers))
        labels = {m["name"]: m["label"] for m in mics}
        zero_since = self._zero_since
        if not canceller:
            status = "no_canceller"
        elif current and current not in labels:
            status = "unplugged"
        elif self._stalled:
            status = "stalled"
        elif zero_since is not None and self._clock() - zero_since >= SILENT_SECONDS:
            status = "silent"
        else:
            status = "working"
        return {
            "status": status,
            "device": labels.get(current, current),
            "current": current,
            "mics": mics,
            "speakers": speakers,
            "current_speakers": current_speakers,
        }
