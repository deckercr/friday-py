"""Friday's settings (voice choice and speed), saved as a small JSON file."""
import json
import os
import tempfile
import threading
from pathlib import Path

from typing import Callable

from fastapi import APIRouter, HTTPException, Request

SETTINGS_PATH = Path(os.environ.get("FRIDAY_SETTINGS_PATH", "~/.config/friday/settings.json")).expanduser()

VOICES = ("sovits", "piper")
SPEED_MIN, SPEED_MAX, SPEED_STEP = 0.7, 1.3, 0.05
UNITS = ("imperial", "metric")
DEFAULTS = {"voice": "sovits", "speed": 0.9, "home": None, "units": "imperial"}


def _valid_speed(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    steps = (value - SPEED_MIN) / SPEED_STEP
    return SPEED_MIN - 1e-9 <= value <= SPEED_MAX + 1e-9 and abs(steps - round(steps)) < 1e-6


def _number(value, low, high) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and low <= value <= high


def _valid_home(value) -> bool:
    if value is None:
        return True
    if not isinstance(value, dict) or set(value) != {"name", "latitude", "longitude"}:
        return False
    name = value["name"]
    return (
        isinstance(name, str)
        and 1 <= len(name) <= 120
        and _number(value["latitude"], -90, 90)
        and _number(value["longitude"], -180, 180)
    )


def _check(key, value) -> None:
    if key == "voice":
        if value not in VOICES:
            raise ValueError(f"voice must be one of {', '.join(VOICES)}")
    elif key == "speed":
        if not _valid_speed(value):
            raise ValueError("speed must be between 0.7 and 1.3 in steps of 0.05")
    elif key == "units":
        if value not in UNITS:
            raise ValueError(f"units must be one of {', '.join(UNITS)}")
    elif key == "home":
        if not _valid_home(value):
            raise ValueError("home must be null or have a name, latitude and longitude")
    else:
        raise ValueError(f"unknown setting: {key}")


class Settings:
    def __init__(self, path: Path):
        self._path = Path(path)
        self._lock = threading.Lock()

    def _read(self) -> dict:
        result = dict(DEFAULTS)
        try:
            data = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return result
        if not isinstance(data, dict):
            return result
        for key in DEFAULTS:
            if key not in data:
                continue
            try:
                _check(key, data.get(key))
            except ValueError:
                continue
            result[key] = round(float(data[key]), 2) if key == "speed" else data[key]
        return result

    def get(self) -> dict:
        with self._lock:
            return self._read()

    def update(self, changes: dict) -> dict:
        if not isinstance(changes, dict):
            raise ValueError("settings must be a JSON object")
        for key, value in changes.items():
            _check(key, value)
        with self._lock:
            new = self._read()
            new.update({k: round(float(v), 2) if k == "speed" else v for k, v in changes.items()})
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".settings-")
            try:
                with os.fdopen(fd, "w") as handle:
                    json.dump(new, handle)
                os.replace(tmp, self._path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            return new


def settings_router(settings: Settings, places: Callable[[str], list[dict]] | None = None) -> APIRouter:
    router = APIRouter()

    @router.get("/api/settings")
    def get_settings() -> dict:
        return settings.get()

    @router.put("/api/settings")
    async def put_settings(request: Request) -> dict:
        try:
            return settings.update(await request.json())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/api/settings/places")
    def find_places(q: str = "") -> dict:
        q = q.strip()
        if not 2 <= len(q) <= 100:
            raise HTTPException(status_code=400, detail="Type 2 to 100 characters to search.")
        if places is None:
            raise HTTPException(status_code=503, detail="The place search isn't available.")
        try:
            return {"places": places(q)}
        except Exception:
            raise HTTPException(status_code=502, detail="The place search didn't answer.")

    return router
