import asyncio

import httpx
import pytest
from fastapi import FastAPI

from app.files import MAX_FILE_BYTES
from app.pairing import Device
from app.pictures import CleanPicture, NotAPicture
from app.screen import ScreenAsks, screen_router

CLEAN = CleanPicture(b"\x89PNG\r\n\x1a\nclean", 64, 32)


def clean(data: bytes) -> CleanPicture:
    if data == b"no picture":
        raise NotAPicture("I can't open that as a picture.")
    return CLEAN


def checked(story, device=None):
    """Runs story(asks, client) with the client as that device."""
    async def run():
        asks, app = ScreenAsks(), FastAPI()
        app.include_router(screen_router(asks, clean=clean))

        async def paired(scope, receive, send):
            await app({**scope, "friday_device": device}, receive, send)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(paired), base_url="http://friday") as client:
            await asyncio.wait_for(story(asks, client), 5)
    asyncio.run(run())


def test_a_ticket_brings_one_picture():
    async def story(asks, client):
        ticket, shot = asks.ask("local")
        assert len(ticket) >= 16
        assert (await client.post(f"/api/screen/{ticket}", content=b"png")).status_code == 204
        assert await shot == CLEAN
        assert (await client.post(f"/api/screen/{ticket}", content=b"png")).status_code == 404
    checked(story)


def test_an_unknown_ticket_is_refused():
    async def story(asks, client):
        assert (await client.post("/api/screen/made-up-ticket-here", content=b"png")).status_code == 404
        assert (await client.delete("/api/screen/made-up-ticket-here")).status_code == 404
    checked(story)


def test_another_device_cant_use_it():
    async def story(asks, client):
        ticket, shot = asks.ask("laptop")
        assert (await client.post(f"/api/screen/{ticket}", content=b"png")).status_code == 404
        assert (await client.delete(f"/api/screen/{ticket}")).status_code == 404
        assert not shot.done()
    checked(story, Device(name="Phone", id="phone"))


def test_after_the_turn_has_ended_the_picture_is_refused():
    async def story(asks, client):
        ticket, _ = asks.ask("local")
        asks.drop(ticket)
        asks.drop(ticket)
        assert (await client.post(f"/api/screen/{ticket}", content=b"png")).status_code == 404
    checked(story)


@pytest.mark.parametrize("body, status", [(b"no picture", 415), (b"x" * (MAX_FILE_BYTES + 1), 413)])
def test_what_is_no_picture_ends_the_wait(body, status):
    async def story(asks, client):
        ticket, shot = asks.ask("local")
        assert (await client.post(f"/api/screen/{ticket}", content=body)).status_code == status
        assert await shot is None
    checked(story)


def test_the_tray_can_say_it_couldnt():
    async def story(asks, client):
        ticket, shot = asks.ask("local")
        assert (await client.delete(f"/api/screen/{ticket}")).status_code == 204
        assert await shot is None
    checked(story)


def test_a_picture_that_comes_after_the_wait_was_given_up_does_no_harm():
    async def story(asks, client):
        ticket, shot = asks.ask("local")
        shot.cancel()
        assert (await client.post(f"/api/screen/{ticket}", content=b"png")).status_code in (204, 404)
    checked(story)
