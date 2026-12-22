"""Friday's settings (voice choice and speed), saved as a small JSON file."""
import json
import os
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

SETTINGS_PATH = Path(os.environ.get("FRIDAY_SETTINGS_PATH", "~/.config/friday/settings.json")).expanduser()

VOICES = ("sovits", "piper")
SPEED_MIN, SPEED_MAX, SPEED_STEP = 0.7, 1.3, 0.05
DEFAULTS = {"voice": "sovits", "speed": 0.9}


def _valid_speed(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    steps = (value - SPEED_MIN) / SPEED_STEP
    return SPEED_MIN - 1e-9 <= value <= SPEED_MAX + 1e-9 and abs(steps - round(steps)) < 1e-6


def _check(key, value) -> None:
    if key == "voice":
        if value not in VOICES:
            raise ValueError(f"voice must be one of {', '.join(VOICES)}")
    elif key == "speed":
        if not _valid_speed(value):
            raise ValueError("speed must be between 0.7 and 1.3 in steps of 0.05")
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


def settings_router(settings: Settings) -> APIRouter:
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

    return router
