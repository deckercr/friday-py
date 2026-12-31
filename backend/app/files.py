"""The pictures given to her, kept in memory only: never on disk, and each
device's apart from another's. What is kept is the clean copy pictures.py made,
never the file as it came, and never its name."""
import asyncio
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace

from fastapi import APIRouter, HTTPException, Request, Response

from app.pictures import CleanPicture, NotAPicture, clean_picture

MAX_WAITING = 4  # given and not sent yet
MAX_KEPT = 12
KEEP_SECONDS = 1800
MAX_FILE_BYTES = 25 * 1024 * 1024
AT_ONCE = 2  # opened at the same time
TOO_BIG_TEXT = "That file is too big, 25 MB is the most."
FULL_TEXT = "Four pictures at a time."
GONE_TEXT = "That picture is no longer kept."


class ShelfFull(Exception):
    """As many wait to be sent as one message may hold."""


@dataclass(frozen=True)
class Picture:
    id: str
    png: bytes
    width: int
    height: int
    owner: int | None  # who was there when it was added, or else the first known speaker it was shown by
    shown: bool  # it has been part of a turn
    by_unknown: bool  # of a turn whose voice nobody knew
    used_at: float


class Shelf:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: dict[str, dict[str, Picture]] = {}  # by device, then id, oldest first
        # By device: who a message typed there now would come from. Set by its session.
        self.typist: dict[str, Callable[[], int | None]] = {}
        self._coming: dict[str, int] = {}  # by device: uploads on their way

    @contextmanager
    def place(self, device: str) -> Iterator[None]:
        """Holds one of the device's places while a file comes in, so no more
        of them than that are ever held at once."""
        waiting = len(self.waiting(device))
        with self._lock:
            if waiting + self._coming.get(device, 0) >= MAX_WAITING:
                raise ShelfFull
            self._coming[device] = self._coming.get(device, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                self._coming[device] -= 1

    def who(self, device: str) -> int | None:
        asked = self.typist.get(device)
        return asked() if asked is not None else None

    def _of(self, device: str) -> dict[str, Picture]:
        """The device's pictures, everybody's lapsed ones dropped. With the lock held."""
        now = self._clock()
        self._kept = {name: fresh for name, kept in self._kept.items()
                      if (fresh := {i: p for i, p in kept.items() if now - p.used_at <= KEEP_SECONDS})}
        return self._kept.get(device, {})

    def add(self, device: str, clean: CleanPicture, owner: int | None = None) -> Picture:
        with self._lock:
            kept = self._of(device)
            if sum(not p.shown for p in kept.values()) >= MAX_WAITING:
                raise ShelfFull
            if len(kept) >= MAX_KEPT:
                del kept[min((p for p in kept.values() if p.shown), key=lambda p: p.used_at).id]
            picture = Picture(secrets.token_urlsafe(16), clean.png, clean.width, clean.height, owner, False, False,
                              self._clock())
            self._kept.setdefault(device, {})[picture.id] = picture
            return picture

    def get(self, device: str, picture_id: str) -> Picture | None:
        with self._lock:
            return self._of(device).get(picture_id)

    def remove(self, device: str, picture_id: str) -> bool:
        with self._lock:
            return self._of(device).pop(picture_id, None) is not None

    def waiting(self, device: str) -> list[Picture]:
        with self._lock:
            return [p for p in self._of(device).values() if not p.shown]

    def waiting_for(self, device: str, speaker_id: int | None) -> list[Picture]:
        """Those that go with this speaker's question: not what somebody else
        added. A voice nobody knows may just not have been recognised."""
        return [p for p in self.waiting(device) if speaker_id is None or p.owner in (None, speaker_id)]

    def shown_to(self, device: str, speaker_id: int | None) -> list[Picture]:
        """What this speaker may be reminded of, the last used at the end. What
        an unknown voice showed is not for whoever is known next."""
        with self._lock:
            return sorted((p for p in self._of(device).values()
                           if p.shown and (p.by_unknown if speaker_id is None else p.owner == speaker_id)),
                          key=lambda p: p.used_at)

    def show(self, device: str, ids: list[str], speaker_id: int | None) -> None:
        """They were part of a turn of this speaker's."""
        with self._lock:
            kept = self._of(device)
            for picture_id in ids:
                if picture_id in kept:
                    picture = kept[picture_id]
                    kept[picture_id] = replace(
                        picture, shown=True, used_at=self._clock(),
                        by_unknown=picture.by_unknown or speaker_id is None,
                        owner=speaker_id if picture.owner is None else picture.owner)


def device_of(scope: dict) -> str:
    """The paired device a request or a session comes from; with nothing
    paired only this machine itself gets in."""
    device = scope.get("friday_device")
    return device.id or device.name if device is not None else "local"


async def _body(request: Request) -> bytes:
    named = request.headers.get("content-length", "")
    if named.isdigit() and int(named) > MAX_FILE_BYTES:
        raise HTTPException(413, TOO_BIG_TEXT)
    data = bytearray()
    async for piece in request.stream():
        data += piece
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, TOO_BIG_TEXT)
    return bytes(data)


def files_router(shelf: Shelf, clean: Callable[[bytes], CleanPicture] = clean_picture) -> APIRouter:
    router = APIRouter()
    opening = asyncio.Semaphore(AT_ONCE)

    @router.post("/api/files")
    async def add(request: Request) -> dict:
        device = device_of(request.scope)
        try:
            with shelf.place(device):
                # Whoever is there now, not whoever speaks while it is on its way.
                owner = await asyncio.to_thread(shelf.who, device)
                data = await _body(request)
                async with opening:
                    picture = shelf.add(device, await asyncio.to_thread(clean, data), owner)
        except NotAPicture as problem:
            raise HTTPException(415, str(problem)) from None
        except ShelfFull:
            raise HTTPException(409, FULL_TEXT) from None
        return {"id": picture.id, "width": picture.width, "height": picture.height}

    @router.get("/api/files")
    def waiting(request: Request) -> dict:
        """For a window opened again: these still go with the next question."""
        return {"waiting": [p.id for p in shelf.waiting(device_of(request.scope))]}

    @router.get("/api/files/{picture_id}")
    def look(picture_id: str, request: Request) -> Response:
        picture = shelf.get(device_of(request.scope), picture_id)
        if picture is None:
            raise HTTPException(404, GONE_TEXT)
        return Response(picture.png, media_type="image/png",
                        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})

    @router.delete("/api/files/{picture_id}", status_code=204)
    def remove(picture_id: str, request: Request) -> None:
        if not shelf.remove(device_of(request.scope), picture_id):
            raise HTTPException(404, GONE_TEXT)

    return router
