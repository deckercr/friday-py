import logging
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.files import KEEP_SECONDS, MAX_FILE_BYTES, MAX_KEPT, Shelf, ShelfFull, files_router
from app.pairing import Device
from app.pictures import CleanPicture, NotAPicture

CLEAN = CleanPicture(b"\x89PNG\r\n\x1a\nclean", 64, 32)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def shelf(clock):
    return Shelf(clock=clock)


def test_a_fifth_waiting_picture_is_refused(shelf):
    kept = [shelf.add("laptop", CLEAN) for _ in range(4)]
    with pytest.raises(ShelfFull):
        shelf.add("laptop", CLEAN)
    assert shelf.waiting("laptop") == kept
    shelf.add("phone", CLEAN)  # another device has its own four


def test_the_thirteenth_drops_the_one_shown_longest_ago(shelf, clock):
    ids = []
    for _ in range(MAX_KEPT):
        picture = shelf.add("laptop", CLEAN)
        ids.append(picture.id)
        clock.now += 1
        shelf.show("laptop", [picture.id], 1)
    shelf.show("laptop", [ids[0]], 1)  # used again
    new = shelf.add("laptop", CLEAN)
    assert shelf.get("laptop", ids[1]) is None
    assert all(shelf.get("laptop", i) for i in (ids[0], *ids[2:], new.id))


def test_a_picture_is_gone_half_an_hour_after_its_last_use(shelf, clock):
    picture = shelf.add("laptop", CLEAN)
    clock.now += 1000
    shelf.show("laptop", [picture.id], None)
    clock.now += KEEP_SECONDS - 1
    assert shelf.get("laptop", picture.id) is not None
    clock.now += 2
    assert shelf.get("laptop", picture.id) is None
    assert shelf.shown_to("laptop", None) == []


def test_a_waiting_picture_lapses_too(shelf, clock):
    shelf.add("laptop", CLEAN)
    clock.now += KEEP_SECONDS + 1
    assert shelf.waiting("laptop") == []


def test_showing_marks_it_and_the_first_known_speaker_owns_it(shelf, clock):
    picture = shelf.add("laptop", CLEAN)
    clock.now += 5
    shelf.show("laptop", [picture.id, "unknown"], None)
    assert shelf.waiting("laptop") == []
    shown = shelf.get("laptop", picture.id)
    assert (shown.shown, shown.owner, shown.used_at) == (True, None, clock.now)
    shelf.show("laptop", [picture.id], 1)
    shelf.show("laptop", [picture.id], 2)
    assert shelf.get("laptop", picture.id).owner == 1


def test_another_device_reaches_nothing(shelf):
    picture = shelf.add("laptop", CLEAN)
    shelf.show("phone", [picture.id], 1)
    assert shelf.get("phone", picture.id) is None
    assert shelf.remove("phone", picture.id) is False
    assert shelf.waiting("phone") == []
    assert shelf.waiting("laptop") == [picture]
    assert shelf.remove("laptop", picture.id) is True
    assert shelf.remove("laptop", picture.id) is False


def test_a_shown_picture_is_for_its_owner(shelf):
    owned, anyones, waiting = (shelf.add("laptop", CLEAN) for _ in range(3))
    shelf.show("laptop", [owned.id], 1)
    shelf.show("laptop", [anyones.id], None)
    assert [p.id for p in shelf.shown_to("laptop", 1)] == [owned.id]
    assert [p.id for p in shelf.shown_to("laptop", 2)] == []  # an unknown voice's is nobody else's
    assert [p.id for p in shelf.shown_to("laptop", None)] == [anyones.id]


def test_a_waiting_picture_is_for_who_added_it(shelf):
    shelf.typist["laptop"] = lambda: 1
    his = shelf.add("laptop", CLEAN, owner=shelf.who("laptop"))
    anyones = shelf.add("laptop", CLEAN, owner=shelf.who("phone"))
    assert [p.id for p in shelf.waiting_for("laptop", 1)] == [his.id, anyones.id]
    assert [p.id for p in shelf.waiting_for("laptop", 2)] == [anyones.id]
    assert [p.id for p in shelf.waiting_for("laptop", None)] == [his.id, anyones.id]  # perhaps just not recognised
    shelf.show("laptop", [his.id], None)
    assert [p.id for p in shelf.shown_to("laptop", 1)] == [his.id] == [p.id for p in shelf.shown_to("laptop", None)]


def client(shelf, clean=lambda data: CLEAN, device=None) -> TestClient:
    app = FastAPI()
    app.include_router(files_router(shelf, clean=clean))

    async def with_device(scope, receive, send):
        if device is not None:
            scope = {**scope, "friday_device": device}
        await app(scope, receive, send)

    return TestClient(with_device)


def test_a_file_is_cleaned_and_kept(shelf):
    given = []

    def clean(data):
        given.append(data)
        return CLEAN

    page = client(shelf, clean)
    answer = page.post("/api/files", content=b"the file")
    assert answer.status_code == 200
    picture_id = answer.json()["id"]
    assert answer.json() == {"id": picture_id, "width": 64, "height": 32}
    assert given == [b"the file"]
    picture = page.get(f"/api/files/{picture_id}")
    assert picture.content == CLEAN.png
    assert picture.headers["content-type"] == "image/png"
    assert picture.headers["x-content-type-options"] == "nosniff"
    assert picture.headers["cache-control"] == "private, no-store"
    assert page.delete(f"/api/files/{picture_id}").status_code == 204
    assert page.delete(f"/api/files/{picture_id}").status_code == 404
    assert page.get(f"/api/files/{picture_id}").status_code == 404


@pytest.mark.parametrize("named_size", [True, False])
def test_too_big_a_file_is_not_read_to_its_end(shelf, named_size):
    sent = 0

    def pieces():
        nonlocal sent
        for _ in range(100):
            sent += 1
            yield b"x" * 1024 * 1024

    headers = {"content-length": str(100 * 1024 * 1024)} if named_size else {}
    app = FastAPI()
    app.include_router(files_router(shelf, clean=lambda data: CLEAN))
    source = pieces()

    async def receive():
        return {"type": "http.request", "body": next(source), "more_body": True}

    answers = []

    async def send(message):
        answers.append(message)

    import asyncio
    asyncio.run(app({"type": "http", "method": "POST", "path": "/api/files", "query_string": b"", "headers": [
        (k.encode(), v.encode()) for k, v in headers.items()]}, receive, send))
    assert answers[0]["status"] == 413
    assert b"That file is too big, 25 MB is the most." in answers[1]["body"]
    assert sent <= (0 if named_size else MAX_FILE_BYTES // (1024 * 1024) + 1)
    assert shelf.waiting("local") == []


def test_what_is_no_picture_says_why(shelf):
    def clean(data):
        raise NotAPicture("I can't open that as a picture.")

    answer = client(shelf, clean).post("/api/files", content=b"%PDF")
    assert answer.status_code == 415
    assert answer.json() == {"detail": "I can't open that as a picture."}


def test_the_fifth_is_refused_without_opening_it(shelf):
    opened = []
    page = client(shelf, lambda data: opened.append(data) or CLEAN)
    assert [page.post("/api/files", content=b"x").status_code for _ in range(5)] == [200] * 4 + [409]
    assert page.post("/api/files", content=b"x").json() == {"detail": "Four pictures at a time."}
    assert len(opened) == 4


def test_each_paired_device_has_its_own(shelf):
    laptop = client(shelf, device=Device("laptop", "aa"))
    phone = client(shelf, device=Device("phone", "bb"))
    picture_id = laptop.post("/api/files", content=b"x").json()["id"]
    assert phone.get(f"/api/files/{picture_id}").status_code == 404
    assert phone.delete(f"/api/files/{picture_id}").status_code == 404
    assert laptop.get(f"/api/files/{picture_id}").status_code == 200


def test_a_name_is_never_logged(shelf, caplog):
    def clean(data):
        raise NotAPicture("no")

    with caplog.at_level(logging.DEBUG, logger="app"):
        client(shelf).post("/api/files?name=secret.png", content=b"x")
        client(shelf, clean).post("/api/files?name=secret.png", content=b"x")
    assert not [r for r in caplog.records if r.name.startswith("app") and "secret" in r.getMessage()]


def test_at_most_two_are_opened_at_once(shelf):
    now, most, lock = 0, 0, threading.Lock()

    def clean(data):
        nonlocal now, most
        with lock:
            now += 1
            most = max(most, now)
        threading.Event().wait(0.1)
        with lock:
            now -= 1
        return CLEAN

    with client(shelf, clean) as page:
        senders = [threading.Thread(target=page.post, args=("/api/files",), kwargs={"content": b"x"}) for _ in range(4)]
        for sender in senders:
            sender.start()
        for sender in senders:
            sender.join()
    assert most == 2
    assert len(shelf.waiting("local")) == 4


def test_a_window_opened_again_finds_what_still_waits(shelf):
    laptop = client(shelf, device=Device("laptop", "aa"))
    ids = [laptop.post("/api/files", content=b"x").json()["id"] for _ in range(3)]
    shelf.show("aa", ids[:1], 1)
    assert laptop.get("/api/files").json() == {"waiting": ids[1:]}
    assert client(shelf, device=Device("phone", "bb")).get("/api/files").json() == {"waiting": []}


def test_uploads_on_their_way_count_and_belong_to_who_began_them(shelf):
    import asyncio

    import httpx

    typing = [1]
    shelf.typist["local"] = lambda: typing[0]
    begun, let_go = [], asyncio.Event()

    async def body():
        begun.append(1)
        yield b"x"
        await let_go.wait()

    async def go():
        app = FastAPI()
        app.include_router(files_router(shelf, clean=lambda data: CLEAN))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://x") as web:
            first = [asyncio.create_task(web.post("/api/files", content=body())) for _ in range(4)]
            while len(begun) < 4:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            fifth = await asyncio.wait_for(web.post("/api/files", content=b"x"), 2)
            typing[0] = 2
            let_go.set()
            return fifth.status_code, [r.status_code for r in await asyncio.gather(*first)]

    assert asyncio.run(go()) == (409, [200] * 4)
    assert {p.owner for p in shelf.waiting("local")} == {1}
    for picture in shelf.waiting("local"):
        shelf.remove("local", picture.id)
    assert client(shelf).post("/api/files", content=b"x").status_code == 200  # the places are free again
