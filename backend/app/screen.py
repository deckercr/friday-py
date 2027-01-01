"""A picture of the laptop's screen comes only when a turn asked for it: the turn
makes a ticket, the tray sends the picture under it, once, and whoever has no
ticket is refused. When to ask is decided in looking.py, from the user's own words."""
import asyncio
import secrets
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import APIRouter, HTTPException, Request

from app.files import body_of, device_of
from app.pictures import CleanPicture, NotAPicture, clean_screen

NOT_ASKED_TEXT = "Nobody asked for the screen."


@dataclass(frozen=True)
class _Ask:
    device: str
    shot: asyncio.Future  # CleanPicture, or None when there is none
    loop: asyncio.AbstractEventLoop

    def end(self, shot: CleanPicture | None) -> None:
        def settle() -> None:
            if not self.shot.done():  # else the turn is over
                self.shot.set_result(shot)
        self.loop.call_soon_threadsafe(settle)


class ScreenAsks:
    def __init__(self):
        self._open: dict[str, _Ask] = {}

    def ask(self, device: str) -> tuple[str, asyncio.Future]:
        """A ticket for this device, and what will come of it."""
        ticket, loop = secrets.token_urlsafe(16), asyncio.get_running_loop()
        self._open[ticket] = _Ask(device, loop.create_future(), loop)
        return ticket, self._open[ticket].shot

    def drop(self, ticket: str) -> None:
        """Nobody waits for it any more."""
        self._open.pop(ticket, None)

    def take(self, ticket: str, device: str) -> _Ask | None:
        """Used up by this, unless it is another device's."""
        ask = self._open.get(ticket)
        return self._open.pop(ticket, None) if ask is not None and ask.device == device else None


def screen_router(asks: ScreenAsks, clean: Callable[[bytes], CleanPicture] = clean_screen) -> APIRouter:
    router = APIRouter()

    def taken(ticket: str, request: Request) -> _Ask:
        ask = asks.take(ticket, device_of(request.scope))
        if ask is None:
            raise HTTPException(404, NOT_ASKED_TEXT)
        return ask

    @router.post("/api/screen/{ticket}", status_code=204)
    async def add(ticket: str, request: Request) -> None:
        ask, shot = taken(ticket, request), None
        try:
            shot = await asyncio.to_thread(clean, await body_of(request))
        except NotAPicture as problem:
            raise HTTPException(415, str(problem)) from None
        finally:
            ask.end(shot)

    @router.delete("/api/screen/{ticket}", status_code=204)
    async def none(ticket: str, request: Request) -> None:
        """The laptop couldn't take one."""
        taken(ticket, request).end(None)

    return router
