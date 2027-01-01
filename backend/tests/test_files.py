import logging
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.documents import CleanDocument, NotADocument, Part
from app.files import KEEP_SECONDS, MAX_FILE_BYTES, MAX_KEPT, Shelf, ShelfFull, files_router
from app.pairing import Device
from app.pictures import CleanPicture, NotAPicture

PNG = b"\x89PNG\r\n\x1a\n"  # by this a file is told to be a picture
CLEAN = CleanPicture(PNG + b"clean", 64, 32)
LETTER = CleanDocument("pdf", (Part("page 1", "Dear Alex,\n"), Part("page 2", "", PNG + b"drawn"), Part("page 3", "Yours")),
                       (), False, 0, False)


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


def client(shelf, clean=lambda data: CLEAN, device=None, read=lambda data: LETTER) -> TestClient:
    app = FastAPI()
    app.include_router(files_router(shelf, clean=clean, read=read))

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
    answer = page.post("/api/files", content=PNG + b"the file")
    assert answer.status_code == 200
    picture_id = answer.json()["id"]
    assert answer.json() == {"id": picture_id, "kind": "picture", "name": "", "label": "Picture"}
    assert given == [PNG + b"the file"]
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

    answer = client(shelf, clean).post("/api/files", content=PNG)
    assert answer.status_code == 415
    assert answer.json() == {"detail": "I can't open that as a picture."}


def test_the_fifth_is_refused_without_opening_it(shelf):
    opened = []
    page = client(shelf, lambda data: opened.append(data) or CLEAN)
    assert [page.post("/api/files", content=PNG).status_code for _ in range(5)] == [200] * 4 + [409]
    assert page.post("/api/files", content=PNG).json() == {"detail": "Four files at a time."}
    assert len(opened) == 4


def test_each_paired_device_has_its_own(shelf):
    laptop = client(shelf, device=Device("laptop", "aa"))
    phone = client(shelf, device=Device("phone", "bb"))
    picture_id = laptop.post("/api/files", content=PNG).json()["id"]
    assert phone.get(f"/api/files/{picture_id}").status_code == 404
    assert phone.delete(f"/api/files/{picture_id}").status_code == 404
    assert laptop.get(f"/api/files/{picture_id}").status_code == 200


def test_a_name_is_never_logged(shelf, caplog):
    def clean(data):
        raise NotAPicture("no")

    with caplog.at_level(logging.DEBUG, logger="app"):
        client(shelf).post("/api/files?name=secret.png", content=PNG)
        client(shelf, clean).post("/api/files?name=secret.png", content=PNG)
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
        senders = [threading.Thread(target=page.post, args=("/api/files",), kwargs={"content": PNG}) for _ in range(4)]
        for sender in senders:
            sender.start()
        for sender in senders:
            sender.join()
    assert most == 2
    assert len(shelf.waiting("local")) == 4


def test_a_window_opened_again_finds_what_still_waits(shelf):
    laptop = client(shelf, device=Device("laptop", "aa"))
    ids = [laptop.post("/api/files", content=PNG).json()["id"] for _ in range(3)]
    shelf.show("aa", ids[:1], 1)
    assert laptop.get("/api/files").json() == {"waiting": [{"id": i, "kind": "picture", "name": "", "label": "Picture"} for i in ids[1:]]}
    assert client(shelf, device=Device("phone", "bb")).get("/api/files").json() == {"waiting": []}


def test_uploads_on_their_way_count_and_belong_to_who_began_them(shelf):
    import asyncio

    import httpx

    typing = [1]
    shelf.typist["local"] = lambda: typing[0]
    begun, let_go = [], asyncio.Event()

    async def body():
        begun.append(1)
        yield PNG
        await let_go.wait()

    async def go():
        app = FastAPI()
        app.include_router(files_router(shelf, clean=lambda data: CLEAN))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://x") as web:
            first = [asyncio.create_task(web.post("/api/files", content=body())) for _ in range(4)]
            while len(begun) < 4:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            fifth = await asyncio.wait_for(web.post("/api/files", content=PNG), 2)
            typing[0] = 2
            let_go.set()
            return fifth.status_code, [r.status_code for r in await asyncio.gather(*first)]

    assert asyncio.run(go()) == (409, [200] * 4)
    assert {p.owner for p in shelf.waiting("local")} == {1}
    for picture in shelf.waiting("local"):
        shelf.remove("local", picture.id)
    assert client(shelf).post("/api/files", content=PNG).status_code == 200  # the places are free again


def test_a_document_is_read_and_kept(shelf):
    given = []
    page = client(shelf, read=lambda data: given.append(data) or LETTER)
    answer = page.post("/api/files", content=b"%PDF-1.7 a letter", headers={"X-File-Name": "My%20letter%20%C3%A9.pdf"})
    assert answer.status_code == 200 and given == [b"%PDF-1.7 a letter"]
    told = answer.json()
    assert told == {"id": told["id"], "kind": "document", "name": "My letter \u00e9.pdf", "label": "PDF, 3 pages"}
    assert page.get("/api/files").json() == {"waiting": [told]}
    assert page.get(f"/api/files/{told['id']}/about").json() == told
    text = page.get(f"/api/files/{told['id']}")
    assert text.text == "[page 1]\nDear Alex,\n[page 2]\n[This page is a picture.]\n[page 3]\nYours\n"
    assert text.headers["content-type"] == "text/plain; charset=utf-8"
    assert text.headers["x-content-type-options"] == "nosniff"
    assert page.delete(f"/api/files/{told['id']}").status_code == 204
    assert page.get(f"/api/files/{told['id']}/about").status_code == 404


def test_a_web_page_comes_back_as_plain_text(shelf):
    page = client(shelf, read=lambda data: CleanDocument("html", (Part("part 1", "<script>alert(1)</script>"),), (), False, 0, False))
    told = page.post("/api/files", content=b"<html>x").json()
    assert page.get(f"/api/files/{told['id']}").headers["content-type"] == "text/plain; charset=utf-8"


def test_each_kind_of_file_says_its_own_why(shelf):
    def no_picture(data):
        raise NotAPicture("That picture is too big for me to open.")

    def no_document(data):
        raise NotADocument("That file is locked with a password.")

    page = client(shelf, no_picture, read=no_document)
    assert page.post("/api/files", content=PNG).json() == {"detail": "That picture is too big for me to open."}
    refused = page.post("/api/files", content=b"%PDF-1.7")
    assert (refused.status_code, refused.json()) == (415, {"detail": "That file is locked with a password."})


def test_an_unknown_kind_is_tried_as_a_picture_first(shelf):
    strange = b"\0\1\2 strange"
    assert client(shelf).post("/api/files", content=strange).json()["kind"] == "picture"

    def no_picture(data):
        raise NotAPicture("no picture")

    def no_document(data):
        raise NotADocument("I can't read that kind of file.")

    answer = client(shelf, no_picture, read=no_document).post("/api/files", content=strange)
    assert answer.json() == {"detail": "I can't read that kind of file."}


def test_pictures_and_documents_share_the_four_places(shelf):
    page = client(shelf)
    sent = [page.post("/api/files", content=c).status_code for c in (PNG, b"%PDF-1", PNG, b"words", b"words")]
    assert sent == [200] * 4 + [409]


@pytest.mark.parametrize("sent, kept", [
    ("a" * 300, "a" * 120), ("evil%0Aname%00.txt", "evilname.txt"), ("gnp%E2%80%AEfdp.exe", "gnpfdp.exe"), ("", ""), ("%ff", "\ufffd")])
def test_a_name_is_cut_and_cleaned(shelf, sent, kept):
    assert client(shelf).post("/api/files", content=b"words", headers={"X-File-Name": sent}).json()["name"] == kept


def test_the_name_of_a_document_is_never_logged(shelf, caplog):
    def no_document(data):
        raise NotADocument("no")

    with caplog.at_level(logging.DEBUG, logger="app"):
        client(shelf).post("/api/files", content=b"words", headers={"X-File-Name": "secret.txt"})
        client(shelf, read=no_document).post("/api/files", content=b"words", headers={"X-File-Name": "secret.txt"})
    assert not [r for r in caplog.records if r.name.startswith("app") and "secret" in r.getMessage()]


def test_a_document_keeps_one_mark_and_is_shown_like_a_picture(shelf):
    letter = shelf.add("laptop", LETTER, owner=1, name="letter.pdf")
    other = shelf.add("laptop", LETTER, owner=1)
    assert len(letter.mark) == 16 and letter.mark != other.mark
    shelf.show("laptop", [letter.id], 1)
    assert shelf.shown_to("laptop", 1)[0].mark == letter.mark
    assert [d.id for d in shelf.waiting_for("laptop", 1)] == [other.id] and shelf.waiting_for("laptop", 2) == []


@pytest.mark.parametrize("kind, headings, label", [
    ("docx", 0, "Word"), ("xlsx", 2, "Excel, 2 sheets"), ("ods", 1, "Spreadsheet, 1 sheet"), ("text", 0, "Text"), ("html", 3, "Web page"),
    ("epub", 3, "Book"), ("rtf", 0, "RTF"), ("odt", 0, "OpenDocument"), ("pptx", 0, "PowerPoint, 1 slide"), ("odp", 0, "Presentation, 1 slide")])
def test_what_a_document_is_called(kind, headings, label):
    titles = tuple(("x", "y") for _ in range(headings))
    assert CleanDocument(kind, (Part("part 1", "x"),), titles, False, 0, False).label == label


def test_a_screenshot_takes_no_place_from_the_files_that_wait(shelf):
    waiting = [shelf.add("laptop", CLEAN) for _ in range(4)]
    close = CleanPicture(CLEAN.png, 64, 32, (("left half", PNG),))
    shot = shelf.add_shot("laptop", close, 1)
    assert shelf.waiting("laptop") == waiting and shot.closer == close.closer
    assert shelf.get("laptop", shot.id) is shot and shot.owner == 1
    shelf.show("laptop", [shot.id], 1)
    assert [p.id for p in shelf.shown_to("laptop", 1)] == [shot.id]


def test_many_screenshots_push_out_only_old_ones(shelf, clock):
    waiting = [shelf.add("laptop", CLEAN) for _ in range(4)]
    shots = []
    for _ in range(MAX_KEPT):
        clock.now += 1
        shots.append(shelf.add_shot("laptop", CLEAN, 1))
    assert shelf.waiting("laptop") == waiting
    assert [shelf.get("laptop", s.id) is not None for s in shots] == [False] * 4 + [True] * 8
