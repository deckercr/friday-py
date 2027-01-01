"""The pictures and documents given to her, kept in memory only: never on disk,
and each device's apart from another's. What is kept is the clean copy pictures.py
or documents.py made, never the file as it came. The name of a document is for
the window alone: it reaches neither her, nor the log, nor the archive."""
import asyncio
import secrets
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request, Response

from app.documents import CleanDocument, NotADocument, clean_document
from app.filekinds import UNKNOWN, is_picture, kind_of
from app.filetext import whole_text
from app.pictures import CleanPicture, NotAPicture, clean_picture

MAX_WAITING = 4  # given and not sent yet
MAX_KEPT = 12
KEEP_SECONDS = 1800
MAX_FILE_BYTES = 25 * 1024 * 1024
AT_ONCE = 2  # opened at the same time
MAX_NAME = 120
TOO_BIG_TEXT = "That file is too big, 25 MB is the most."
FULL_TEXT = "Four files at a time."
GONE_TEXT = "That file is no longer kept."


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
    closer: tuple[tuple[str, bytes], ...] = ()  # as in CleanPicture
    added_at: float = 0.0
    shot: bool = False  # taken of the screen because of a question, so it waits for none


@dataclass(frozen=True)
class Document:
    id: str
    name: str  # for the window only
    clean: CleanDocument
    mark: str  # tells her where its words begin and end; the file can't know it
    owner: int | None  # these four as in Picture
    shown: bool
    by_unknown: bool
    used_at: float
    # The numbers of the parts she looked up, the newest last; every copy of this shares it.
    looked_up: list[int] = field(default_factory=list, compare=False)


File = Picture | Document


def _waits(file: File) -> bool:
    """It goes with the next question."""
    return not file.shown and not (isinstance(file, Picture) and file.shot)


class Shelf:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._kept: dict[str, dict[str, File]] = {}  # by device, then id, oldest first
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

    def _of(self, device: str) -> dict[str, File]:
        """The device's files, everybody's lapsed ones dropped. With the lock held."""
        now = self._clock()
        self._kept = {name: fresh for name, kept in self._kept.items()
                      if (fresh := {i: p for i, p in kept.items() if now - p.used_at <= KEEP_SECONDS})}
        return self._kept.get(device, {})

    def add(self, device: str, clean: CleanPicture | CleanDocument, owner: int | None = None, name: str = "") -> File:
        with self._lock:
            if sum(map(_waits, self._of(device).values())) >= MAX_WAITING:
                raise ShelfFull
            self._make_room(device)
            file_id, now = secrets.token_urlsafe(16), self._clock()
            if isinstance(clean, CleanDocument):
                file = Document(file_id, name, clean, secrets.token_hex(8), owner, False, False, now)
            else:
                file = Picture(file_id, clean.png, clean.width, clean.height, owner, False, False, now)
            self._kept.setdefault(device, {})[file.id] = file
            return file

    def add_shot(self, device: str, clean: CleanPicture, owner: int | None) -> Picture:
        """A picture of the screen, for the turn that asked for it."""
        with self._lock:
            self._make_room(device)
            now = self._clock()
            shot = Picture(secrets.token_urlsafe(16), clean.png, clean.width, clean.height, owner, False, False,
                           now, clean.closer, added_at=now, shot=True)
            self._kept.setdefault(device, {})[shot.id] = shot
            return shot

    def age(self, shot: Picture) -> float:
        """Seconds since the screen looked like that."""
        return self._clock() - shot.added_at

    def _make_room(self, device: str) -> None:
        """Drops the one used longest ago when it is full. With the lock held."""
        kept = self._of(device)
        if len(kept) >= MAX_KEPT:
            del kept[min((p for p in kept.values() if not _waits(p)), key=lambda p: p.used_at).id]

    def get(self, device: str, picture_id: str) -> File | None:
        with self._lock:
            return self._of(device).get(picture_id)

    def remove(self, device: str, picture_id: str) -> bool:
        with self._lock:
            return self._of(device).pop(picture_id, None) is not None

    def waiting(self, device: str) -> list[File]:
        with self._lock:
            return [p for p in self._of(device).values() if _waits(p)]

    def waiting_for(self, device: str, speaker_id: int | None) -> list[File]:
        """Those that go with this speaker's question: not what somebody else
        added. A voice nobody knows may just not have been recognised."""
        return [p for p in self.waiting(device) if speaker_id is None or p.owner in (None, speaker_id)]

    def shown_to(self, device: str, speaker_id: int | None) -> list[File]:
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


async def body_of(request: Request) -> bytes:
    named = request.headers.get("content-length", "")
    if named.isdigit() and int(named) > MAX_FILE_BYTES:
        raise HTTPException(413, TOO_BIG_TEXT)
    data = bytearray()
    async for piece in request.stream():
        data += piece
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, TOO_BIG_TEXT)
    return bytes(data)


def _name(request: Request) -> str:
    """What the file is called, for the window: no line breaks, nothing unseen."""
    name = unquote(request.headers.get("x-file-name", ""))
    return "".join(c for c in name if unicodedata.category(c)[0] != "C")[:MAX_NAME]


def _about(file: File) -> dict:
    """What the window says of it."""
    if isinstance(file, Document):
        return {"id": file.id, "kind": "document", "name": file.name, "label": file.clean.label}
    return {"id": file.id, "kind": "picture", "name": "", "label": "Picture"}


def files_router(shelf: Shelf, clean: Callable[[bytes], CleanPicture] = clean_picture,
                 read: Callable[[bytes], CleanDocument] = clean_document) -> APIRouter:
    router = APIRouter()
    opening = asyncio.Semaphore(AT_ONCE)

    def opened(data: bytes) -> CleanPicture | CleanDocument:
        """By what it is, so that a refusal speaks of the right thing."""
        if is_picture(data):
            return clean(data)
        if kind_of(data) == UNKNOWN:
            try:
                return clean(data)
            except NotAPicture:
                pass  # no document either, and that says so
        return read(data)

    def kept(file_id: str, request: Request) -> File:
        file = shelf.get(device_of(request.scope), file_id)
        if file is None:
            raise HTTPException(404, GONE_TEXT)
        return file

    @router.post("/api/files")
    async def add(request: Request) -> dict:
        device = device_of(request.scope)
        try:
            with shelf.place(device):
                # Whoever is there now, not whoever speaks while it is on its way.
                owner = await asyncio.to_thread(shelf.who, device)
                data = await body_of(request)
                async with opening:
                    file = shelf.add(device, await asyncio.to_thread(opened, data), owner, _name(request))
        except (NotAPicture, NotADocument) as problem:
            raise HTTPException(415, str(problem)) from None
        except ShelfFull:
            raise HTTPException(409, FULL_TEXT) from None
        return _about(file)

    @router.get("/api/files")
    def waiting(request: Request) -> dict:
        """For a window opened again: these still go with the next question."""
        return {"waiting": [_about(file) for file in shelf.waiting(device_of(request.scope))]}

    @router.get("/api/files/{file_id}/about")
    def about(file_id: str, request: Request) -> dict:
        """For a message in the chat, which knows only the ids."""
        return _about(kept(file_id, request))

    @router.get("/api/files/{file_id}")
    def look(file_id: str, request: Request) -> Response:
        """A picture, or the words of a document just as she gets them."""
        file = kept(file_id, request)
        document = isinstance(file, Document)
        return Response(whole_text(file.clean) if document else file.png,
                        media_type="text/plain; charset=utf-8" if document else "image/png",
                        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})

    @router.delete("/api/files/{file_id}", status_code=204)
    def remove(file_id: str, request: Request) -> None:
        if not shelf.remove(device_of(request.scope), file_id):
            raise HTTPException(404, GONE_TEXT)

    return router
