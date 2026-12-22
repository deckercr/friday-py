"""How Friday's mic is doing, for the window's Settings tab and light.

The mic thread feeds every block in (cheap: no subprocess, no maths beyond a
zero test); a separate thread calls check() now and then, which asks pactl
which mics and speakers exist and reads the echo canceller's state file for
the ones it uses (the same file deploy/laptop/echo-cancel.sh writes).

The devices are only listed while a window has Settings open (check with
devices=True); otherwise the status comes from the sound alone, and the facts
of the last device check are not used (a stale "unplugged" would outlive a
replug).

Status, first match wins:
  no_canceller  the canceller's mic node (friday-ec-source) is missing, or pactl
                failed (device check only)
  unplugged     the canceller's chosen mic is not among the inputs (device check only)
  stalled       the mic helper is being replaced (no block since it stalled);
                after 6 s of that, silent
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
# Stalled this long: the helper keeps being replaced and nothing comes; say so as silent.
STALLED_REPLUG_SECONDS = 6.0
# The mic level meter: the latest block's RMS in dB below full scale, mapped
# linearly from LEVEL_FLOOR_DB (0) to LEVEL_CEILING_DB (1) and clamped. Measured
# on the Yeti through the canceller: a quiet room is RMS ~96 (-51 dB -> 0),
# normal speech a few thousand (3000: -21 dB -> ~0.62), shouting -3 dB or more
# -> 1. This is the only place the level is scaled; the page shows it as is.
LEVEL_FLOOR_DB = -50.0
LEVEL_CEILING_DB = -3.0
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


def _percent(value) -> "int | None":
    try:
        return int(str(value).strip().rstrip("%"))
    except ValueError:
        return None


def device_volume(text: "str | None", name: str):
    """(volume percent, normal level percent) of the input or output called `name`
    from `pactl -f json list sources|sinks` output: the volume is the average over its
    channels, the normal level is base_volume (0 dB). None for what isn't there."""
    try:
        entries = json.loads(text) if text else []
    except ValueError:
        return None, None
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or entry.get("name") != name:
            continue
        channels = entry.get("volume")
        percents = [
            _percent(c.get("value_percent")) for c in channels.values() if isinstance(c, dict)
        ] if isinstance(channels, dict) else []
        percents = [p for p in percents if p is not None]
        volume = round(sum(percents) / len(percents)) if percents else None
        base = entry.get("base_volume")
        return volume, (_percent(base.get("value_percent")) if isinstance(base, dict) else None)
    return None, None


source_volume = device_volume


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
        self._stalled_since = clock()
        self._zero_since = None   # when the current run of all-zero blocks began
        self._latest = b""
        # The last device check, kept for the pickers (never for the status).
        self._devices = {"device": "", "current": "", "mics": [], "speakers": [], "current_speakers": "",
                         "volume": None, "base_volume": None, "speakers_volume": None}

    # -- mic thread

    def feed_chunk(self, chunk: bytes) -> None:
        self._latest = chunk
        self._stalled = False
        self._stalled_since = None
        if chunk.strip(b"\x00"):
            self._zero_since = None
        elif self._zero_since is None:
            self._zero_since = self._clock()

    def on_event(self, kind: str) -> None:
        if kind == "stalled":
            if not self._stalled:
                self._stalled_since = self._clock()
            self._stalled = True
            self._zero_since = None

    # -- any other thread

    def level(self) -> float:
        """Where the level meter stands for the latest block, 0..1 (see LEVEL_FLOOR_DB)."""
        chunk = self._latest
        if len(chunk) < 2:
            return 0.0
        samples = np.frombuffer(chunk[: len(chunk) // 2 * 2], dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        if rms < 1:
            return 0.0
        db = 20 * np.log10(rms / 32768)
        return float(min(1.0, max(0.0, (db - LEVEL_FLOOR_DB) / (LEVEL_CEILING_DB - LEVEL_FLOOR_DB))))

    def current_mic(self) -> str:
        """The mic the canceller uses, from its state file ("" when unknown)."""
        return read_state(self._state_path).get("mic", "")

    def current_speakers(self) -> str:
        """The real speakers the canceller plays to, from its state file ("" when unknown)."""
        return read_state(self._state_path).get("speakers", "")

    def _list(self, kind: str):
        try:
            return self._run_pactl(kind)
        except Exception as exc:  # noqa: BLE001 - a broken pactl reads as "no canceller"
            print(f"Mic status: listing {kind} failed ({exc!r})")
            return None

    def check(self, devices: bool = True) -> dict:
        """The status and the device lists. devices=False never runs pactl:
        the status comes from the sound, the lists from the last device check."""
        status = None
        if devices:
            sources_text = self._list("sources")
            mics, source_names = parse_devices(sources_text)
            sinks_text = self._list("sinks")
            speakers, _ = parse_devices(sinks_text)
            state = read_state(self._state_path)
            current, current_speakers = state.get("mic", ""), state.get("speakers", "")
            labels = {m["name"]: m["label"] for m in mics}
            volume, base_volume = device_volume(sources_text, current) if current else (None, None)
            speakers_volume = device_volume(sinks_text, current_speakers)[0] if current_speakers else None
            self._devices = {
                "device": labels.get(current, current),
                "current": current,
                "mics": mics,
                "speakers": speakers,
                "current_speakers": current_speakers,
                "volume": volume,
                "base_volume": base_volume,
                "speakers_volume": speakers_volume,
            }
            if CANCELLER_SOURCE not in source_names:
                status = "no_canceller"
            elif current and current not in labels:
                status = "unplugged"
        zero_since = self._zero_since
        if status is not None:
            pass
        elif self._stalled:
            since = self._stalled_since
            long_stall = since is not None and self._clock() - since >= STALLED_REPLUG_SECONDS
            status = "silent" if long_stall else "stalled"
        elif zero_since is not None and self._clock() - zero_since >= SILENT_SECONDS:
            status = "silent"
        else:
            status = "working"
        return {"status": status, **self._devices}
