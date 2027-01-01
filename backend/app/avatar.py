"""Her avatars: VRM files in one folder on this machine, one of them worn."""
import asyncio
import contextlib
import hashlib
import os
import re
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.requests import ClientDisconnect

from app.settings import Settings, valid_view
from app.vrm_check import NotAnAvatar, check_vrm

AVATAR_PATH = Path(os.environ.get("FRIDAY_AVATAR_PATH", "~/.config/friday/avatar/friday.vrm")).expanduser()
MAX_AVATAR_BYTES = 100 * 1024 * 1024
MAX_AVATARS = 10
MAX_NAME = 80
QUIET_SECONDS = 60.0  # an upload that says nothing for this long is gone
UPLOAD_PREFIX = ".upload-"
TOO_BIG = "That file is too big, 100 MB is the most."
FULL = f"She has {MAX_AVATARS} avatars already. Remove one first."
UNKNOWN = "She has no avatar with that name."


def _matches(header: str, etag: str) -> bool:
    for candidate in header.split(","):
        candidate = candidate.strip().removeprefix("W/")
        if candidate == "*" or candidate == etag:
            return True
    return False


def clean_name(name: str) -> str:
    """A plain file name made from what the page sent. ValueError if nothing is left of it."""
    base = re.split(r"[/\\]", name)[-1]
    stem, dot, ending = base.rpartition(".")
    if not dot or ending.lower() != "vrm":
        raise ValueError("Choose a .vrm file.")
    stem = "".join(c if c.isalnum() or c in " ._-()" else "_" for c in stem).strip(" .")
    while len(stem) > MAX_NAME - 4 or len(stem.encode()) > 200:  # a file system counts bytes
        stem = stem[:-1]
    stem = stem.rstrip(" .")
    if not stem:
        raise ValueError("That file needs a name.")
    return stem + ".vrm"


class Avatars:
    def __init__(self, folder: Path, first: str, settings: Settings):
        """`first` is worn until another one is chosen."""
        self._folder, self._first, self._settings = Path(folder), first, settings
        self._lock = threading.RLock()
        self._coming = 0
        for left in self._folder.glob(UPLOAD_PREFIX + "*"):  # from a crash
            with contextlib.suppress(OSError):
                left.unlink()

    def names(self) -> list[str]:
        try:
            found = list(self._folder.iterdir())
        except OSError:
            return []
        return sorted((p.name for p in found if p.suffix.lower() == ".vrm" and not p.name.startswith(".")
                       and not p.is_symlink() and p.is_file()), key=lambda name: (name.lower(), name))

    def path(self, name) -> Path | None:
        """Only for a file that is listed, so no name leads out of the folder."""
        return self._folder / name if isinstance(name, str) and name in self.names() else None

    def current(self) -> tuple[str | None, bool]:
        """(the one worn, whether the chosen one is gone)"""
        chosen, there = self._settings.get()["avatar"], self.names()
        if chosen in there:
            return chosen, False
        return (self._first if self._first in there else there[0] if there else None), chosen is not None

    def listed(self) -> dict:
        current, missing = self.current()
        avatars = []
        for name in self.names():
            with contextlib.suppress(OSError):  # removed just now
                avatars.append({"name": name, "size": (self._folder / name).stat().st_size})
        return {"current": current, "missing": missing, "avatars": avatars}

    def choose(self, name) -> bool:
        with self._lock:
            if self.path(name) is None:
                return False
            self._settings.update({"avatar": name})
            return True

    def set_view(self, name, view: dict | None) -> bool:
        with self._lock:
            if self.path(name) is None:
                return False
            views = self._settings.get()["views"]
            views.pop(name, None)
            if view is not None:
                views[name] = view
            self._settings.update({"views": views})
            return True

    def remove(self, name: str) -> bool:
        """ValueError for the one she wears."""
        with self._lock:
            path = self.path(name)
            if path is None:
                return False
            if name == self.current()[0]:
                raise ValueError("She is wearing that one. Choose another one first.")
            path.unlink(missing_ok=True)
            views = self._settings.get()["views"]
            if views.pop(name, None) is not None:
                self._settings.update({"views": views})
            return True

    @contextlib.contextmanager
    def place(self):
        """A place for one more, and the file it is written to. OverflowError when full."""
        with self._lock:
            if len(self.names()) + self._coming >= MAX_AVATARS:
                raise OverflowError(FULL)
            self._coming += 1
        path = None
        try:
            self._folder.mkdir(parents=True, exist_ok=True)
            handle, path = tempfile.mkstemp(dir=self._folder, prefix=UPLOAD_PREFIX)
            with os.fdopen(handle, "wb") as file:
                yield file, Path(path)
        finally:
            if path is not None:
                Path(path).unlink(missing_ok=True)
            with self._lock:
                self._coming -= 1

    def keep(self, written: Path, name: str) -> str:
        with self._lock:
            stem, number, free = name[:-4], 2, name
            while os.path.lexists(self._folder / free):
                more = f" ({number})"
                free, number = stem[:MAX_NAME - 4 - len(more)].rstrip() + more + ".vrm", number + 1
            os.replace(written, self._folder / free)
            return free


async def _pieces(request: Request):
    stream = request.stream()
    while True:
        try:
            async with asyncio.timeout(QUIET_SECONDS):
                piece = await anext(stream)
        except StopAsyncIteration:
            return
        except TimeoutError:
            raise ClientDisconnect() from None
        yield piece


async def _read_to_the_end(pieces) -> None:
    """A page that is still sending doesn't hear a "no". Up to a point."""
    size = 0
    async for piece in pieces:
        size += len(piece)
        if size > MAX_AVATAR_BYTES:
            return


async def _asked(request: Request) -> dict:
    try:
        asked = await request.json()
    except ValueError:
        asked = None
    if not isinstance(asked, dict):
        raise HTTPException(400, "That isn't something she understands.")
    return asked


def avatar_router(avatars: Avatars) -> APIRouter:
    router = APIRouter()

    def serve(name: str | None, request: Request) -> Response:
        path = avatars.path(name)
        try:
            stat = path.stat() if path is not None else None
        except OSError:
            stat = None
        if stat is None:
            raise HTTPException(status_code=404, detail="avatar not found")
        # The model is 25 MB: let the window keep it, but check before reuse.
        headers = {"Cache-Control": "no-cache", "ETag": f'"{stat.st_size:x}-{stat.st_mtime_ns:x}-{hashlib.sha256(name.encode()).hexdigest()[:12]}"'}
        if _matches(request.headers.get("if-none-match", ""), headers["ETag"]):
            return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type="model/gltf-binary", headers=headers)

    @router.get("/api/avatar")
    def get_avatar(request: Request) -> Response:
        return serve(avatars.current()[0], request)

    @router.get("/api/avatars")
    def get_avatars() -> dict:
        return avatars.listed()

    @router.get("/api/avatars/{name}")
    def get_one(name: str, request: Request) -> Response:
        return serve(name, request)

    @router.post("/api/avatars")
    async def add(request: Request, name: str = "") -> dict:
        pieces = _pieces(request)
        try:
            clean = clean_name(name)
            with avatars.place() as (file, written):
                size = 0
                async for piece in pieces:
                    size += len(piece)
                    if size > MAX_AVATAR_BYTES:
                        raise HTTPException(413, TOO_BIG)
                    await asyncio.to_thread(file.write, piece)
                file.flush()
                await asyncio.to_thread(check_vrm, written)
                return {"name": await asyncio.to_thread(avatars.keep, written, clean)}
        except ClientDisconnect:
            raise HTTPException(400, "The file didn't come whole.") from None
        except (NotAnAvatar, OverflowError, HTTPException, ValueError, OSError) as problem:
            refused = problem
        with contextlib.suppress(ClientDisconnect):
            await _read_to_the_end(pieces)
        if isinstance(refused, HTTPException):
            raise refused
        if isinstance(refused, OSError):
            print(f"Could not keep an avatar ({refused})")
            raise HTTPException(507, "Mindforge couldn't store that file.")
        raise HTTPException(415 if isinstance(refused, NotAnAvatar) else 409 if isinstance(refused, OverflowError) else 400, str(refused))

    @router.delete("/api/avatars/{name}")
    def remove(name: str) -> dict:
        try:
            found = avatars.remove(name)
        except ValueError as problem:
            raise HTTPException(409, str(problem)) from None
        if not found:
            raise HTTPException(404, UNKNOWN)
        return {"ok": True}

    @router.put("/api/avatar/choice")
    async def choose(request: Request) -> dict:
        if not await asyncio.to_thread(avatars.choose, (await _asked(request)).get("name")):
            raise HTTPException(404, UNKNOWN)
        return {"ok": True}

    @router.put("/api/avatar/view")
    async def view(request: Request) -> dict:
        asked = await _asked(request)
        if avatars.path(asked.get("name")) is None:
            raise HTTPException(404, UNKNOWN)
        if "view" not in asked or (asked["view"] is not None and not valid_view(asked["view"])):
            raise HTTPException(400, "That view can't be kept.")
        if not await asyncio.to_thread(avatars.set_view, asked["name"], asked["view"]):
            raise HTTPException(404, UNKNOWN)
        return {"ok": True}

    return router
