"""How Friday's mic is doing, for the window's Settings tab and light.

The mic thread feeds every block in (cheap: no subprocess, no maths beyond a
zero test); a separate thread calls check() now and then, which asks pactl
which mics and speakers exist and reads the echo canceller's state file for
the ones it uses (the same file deploy/laptop/echo-cancel.sh writes).

Status, first match wins:
  no_canceller  the canceller's mic node (friday-ec-source) is missing, or pactl failed
  unplugged     the canceller's chosen mic is not among the inputs
  stalled       the mic helper is being replaced (no block since it stalled)
  silent        blocks arrive but every sample has been exactly 0 for 3 s
  working       otherwise
"""
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

SILENT_SECONDS = 3.0
PACTL_TIMEOUT_SECONDS = 2
CANCELLER_SOURCE = "friday-ec-source"
ECHO_CANCEL_SCRIPT = Path(__file__).resolve().parent.parent / "deploy/laptop/echo-cancel.sh"
# Same path and override as echo-cancel.sh's $STATE.
DEFAULT_STATE_PATH = Path(
    os.environ.get("FRIDAY_EC_STATE") or Path.home() / ".config/friday/echo-cancel.devices"
)


def parse_devices(text: "str | None"):
    """`pactl -f json list sources|sinks` output -> (devices to offer, every
    node name seen). Monitors and the canceller's own nodes are not offered.
    None or unreadable output means nothing."""
    try:
        entries = json.loads(text) if text else []
    except ValueError:
        return [], set()
    devices, names = [], set()
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "")
        if not name:
            continue
        names.add(name)
        if name.endswith(".monitor") or name.startswith("friday-ec-"):
            continue
        label = " ".join(str(entry.get("description") or name).split())
        devices.append({"name": name, "label": label})
    return devices, names


def read_state(path: Path) -> dict:
    """The canceller's state file ("speakers=...", "mic=...") as a dict; {} if missing."""
    try:
        text = Path(path).read_text()
    except OSError:
        return {}
    state = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key not in state:
            state[key] = value
    return state


def pactl_lister(runner=subprocess.run) -> Callable[[str], "str | None"]:
    """A callable that runs `pactl -f json list <kind>` and returns its
    output, or None when it fails."""

    def run(kind: str):
        try:
            result = runner(
                ["pactl", "-f", "json", "list", kind],
                capture_output=True, text=True, timeout=PACTL_TIMEOUT_SECONDS, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Mic status: pactl failed ({exc!r})")
            return None
        return result.stdout if result.returncode == 0 else None

    return run


class MicStatus:
    def __init__(self, run_pactl=None, state_path: "Path | None" = None, clock=time.monotonic):
        self._run_pactl = run_pactl or pactl_lister()
        self._state_path = state_path or DEFAULT_STATE_PATH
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

    def _list(self, kind: str):
        try:
            return self._run_pactl(kind)
        except Exception as exc:  # noqa: BLE001 - a broken pactl reads as "no canceller"
            print(f"Mic status: listing {kind} failed ({exc!r})")
            return None

    def check(self) -> dict:
        mics, source_names = parse_devices(self._list("sources"))
        speakers, _ = parse_devices(self._list("sinks"))
        state = read_state(self._state_path)
        current, current_speakers = state.get("mic", ""), state.get("speakers", "")
        canceller = CANCELLER_SOURCE in source_names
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
