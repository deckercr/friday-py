import asyncio
import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.avatar as avatar_module
from app.avatar import Avatars, avatar_router
from app.settings import Settings
from tests.vrm_files import make_vrm

GLB_BYTES = b"glTF\x02\x00\x00\x00rest"


def make_client(path):
    app = FastAPI()
    app.include_router(avatar_router(Avatars(path.parent, path.name, Settings(path.parent / "settings.json"))))
    return TestClient(app)


def test_avatar_is_served(tmp_path):
    path = tmp_path / "friday.vrm"
    path.write_bytes(GLB_BYTES)
    response = make_client(path).get("/api/avatar")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("model/gltf-binary")
    assert response.content == GLB_BYTES


def test_avatar_missing_is_404(tmp_path):
    response = make_client(tmp_path / "friday.vrm").get("/api/avatar")
    assert response.status_code == 404


def test_avatar_appears_without_restart(tmp_path):
    path = tmp_path / "friday.vrm"
    client = make_client(path)
    assert client.get("/api/avatar").status_code == 404
    path.write_bytes(GLB_BYTES)
    response = client.get("/api/avatar")
    assert response.status_code == 200
    assert response.content == GLB_BYTES


def served(tmp_path, content=GLB_BYTES):
    path = tmp_path / "friday.vrm"
    path.write_bytes(content)
    return path, make_client(path)


def test_avatar_response_must_be_revalidated(tmp_path):
    _, client = served(tmp_path)
    response = client.get("/api/avatar")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["etag"].startswith('"')


def test_matching_etag_gets_304(tmp_path):
    _, client = served(tmp_path)
    etag = client.get("/api/avatar").headers["etag"]
    for header in (etag, "W/" + etag, '"other", ' + etag, "*"):
        response = client.get("/api/avatar", headers={"If-None-Match": header})
        assert response.status_code == 304, header
        assert response.content == b""
        assert response.headers["etag"] == etag
        assert response.headers["cache-control"] == "no-cache"


def test_stale_etag_gets_full_body(tmp_path):
    _, client = served(tmp_path)
    response = client.get("/api/avatar", headers={"If-None-Match": '"stale"'})
    assert response.status_code == 200
    assert response.content == GLB_BYTES


def test_changed_file_gets_new_etag(tmp_path):
    path, client = served(tmp_path)
    old = client.get("/api/avatar").headers["etag"]
    path.write_bytes(b"glTF\x02\x00\x00\x00different")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    response = client.get("/api/avatar", headers={"If-None-Match": old})
    assert response.status_code == 200
    assert response.headers["etag"] != old
    assert response.content.endswith(b"different")


VIEW = {"pos": [0, 0.1, 1.5], "target": [0, 0, 0]}


@pytest.fixture
def folder(tmp_path):
    made = tmp_path / "avatar"
    made.mkdir()
    (made / "friday.vrm").write_bytes(make_vrm())
    return made


@pytest.fixture
def client(folder):
    app = FastAPI()
    app.include_router(avatar_router(Avatars(folder, "friday.vrm", Settings(folder.parent / "settings.json"))))
    return TestClient(app)


def names(client):
    return [a["name"] for a in client.get("/api/avatars").json()["avatars"]]


def upload(client, name, data=None):
    return client.post("/api/avatars", params={"name": name}, content=make_vrm() if data is None else data)


def files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_an_avatar_is_added_chosen_and_removed(client, folder):
    assert client.get("/api/avatars").json() == {"current": "friday.vrm", "missing": False,
                                                 "avatars": [{"name": "friday.vrm", "size": len(make_vrm())}]}
    other = make_vrm(True)
    assert upload(client, "elf.vrm", other).json() == {"name": "elf.vrm"}
    assert client.get("/api/avatars").json()["current"] == "friday.vrm"  # adding is not choosing
    assert client.put("/api/avatar/choice", json={"name": "elf.vrm"}).status_code == 200
    assert client.get("/api/avatar").content == other == client.get("/api/avatars/elf.vrm").content
    assert client.delete("/api/avatars/elf.vrm").status_code == 409
    assert client.delete("/api/avatars/friday.vrm").status_code == 200
    assert client.delete("/api/avatars/friday.vrm").status_code == 404
    assert files(folder) == ["elf.vrm"]


def test_each_avatar_has_its_own_address_that_answers_unchanged(client):
    answer = client.get("/api/avatars/friday.vrm")
    assert answer.headers["cache-control"] == "no-cache"
    again = client.get("/api/avatars/friday.vrm", headers={"If-None-Match": answer.headers["etag"]})
    assert again.status_code == 304 and again.content == b""


@pytest.mark.parametrize("name", ["../../x.vrm", "a/b.vrm", "..\\y.vrm", ".vrm", "...vrm", "x.exe", "", "a" * 300 + ".vrm", "a\nb.vrm", "\u00e9\U0001f600" * 60 + ".vrm",
                                  ".upload-x.vrm", "a\0.vrm", "\u4e2d" * 200 + ".vrm"])
def test_no_name_leaves_the_folder(client, folder, name):
    answer = upload(client, name)
    assert answer.status_code in (200, 400)
    if answer.status_code == 200:
        made = answer.json()["name"]
        assert "/" not in made and "\\" not in made and "\n" not in made and not made.startswith(".") and len(made) <= 80
        assert made in names(client) and client.get("/api/avatars/" + made).status_code == 200
    assert files(folder.parent) in (["avatar"], ["avatar", "settings.json"])


def test_the_same_name_twice_keeps_both(client):
    assert [upload(client, "elf.vrm").json()["name"] for _ in range(3)] == ["elf.vrm", "elf (2).vrm", "elf (3).vrm"]


def test_ten_are_the_most(client):
    assert [upload(client, f"{i}.vrm").status_code for i in range(10)] == [200] * 9 + [409]


def test_a_refused_file_leaves_the_folder_as_it_was(client, folder, monkeypatch):
    before = files(folder)
    assert upload(client, "a.vrm", b"no avatar").status_code == 415
    monkeypatch.setattr(avatar_module, "MAX_AVATAR_BYTES", len(make_vrm()) - 1)
    assert upload(client, "a.vrm").status_code == 413
    assert client.post("/api/avatars?name=a.vrm", content=iter([make_vrm()])).status_code == 413  # its size not told
    assert files(folder) == before
    monkeypatch.setattr(avatar_module, "MAX_AVATAR_BYTES", len(make_vrm()))
    assert upload(client, "a.vrm").status_code == 200


def send(app, messages):
    """An upload piece by piece, as it comes over the network."""
    async def run():
        pieces, sent = iter(messages), []

        async def receive():
            piece = next(pieces)
            if piece == "silence":
                await asyncio.sleep(60)
            return piece

        async def answer(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": "/api/avatars", "raw_path": b"/api/avatars",
                 "query_string": b"name=a.vrm", "headers": [], "scheme": "http", "server": ("x", 1), "client": ("x", 2), "root_path": ""}
        await app(scope, receive, answer)
        return sent
    return asyncio.run(run())


@pytest.mark.parametrize("end", [{"type": "http.disconnect"}, "silence"])
def test_a_broken_off_upload_leaves_nothing(client, folder, monkeypatch, end):
    monkeypatch.setattr(avatar_module, "QUIET_SECONDS", 0.05)
    before = files(folder)
    send(client.app, [{"type": "http.request", "body": make_vrm()[:50], "more_body": True}, end])
    assert files(folder) == before and names(client) == ["friday.vrm"]
    assert [upload(client, f"{i}.vrm").status_code for i in range(9)] == [200] * 9  # nor does it hold a place


def test_leftovers_of_a_crash_go_at_the_start(folder):
    (folder / ".upload-abc").write_bytes(b"half")
    (folder / "elf.vrm").write_bytes(make_vrm())
    avatars = Avatars(folder, "friday.vrm", Settings(folder.parent / "settings.json"))
    assert files(folder) == ["elf.vrm", "friday.vrm"] and avatars.names() == ["elf.vrm", "friday.vrm"]


def test_an_unknown_avatar_can_be_nothing(client):
    for name in ("gone.vrm", "../settings.json", None, 3, ["friday.vrm"]):
        assert client.put("/api/avatar/choice", json={"name": name}).status_code == 404
        assert client.put("/api/avatar/view", json={"name": name, "view": VIEW}).status_code == 404
    assert client.get("/api/avatars/gone.vrm").status_code == 404 == client.get("/api/avatars/..%2Fsettings.json").status_code
    for body in ("no json", "[1]", "3", "{}"):
        assert client.put("/api/avatar/choice", content=body).status_code in (400, 404)
        assert client.put("/api/avatar/view", content=body).status_code in (400, 404)


def test_a_chosen_file_that_is_gone_means_another_one(client, folder):
    for name in ("b.vrm", "a.vrm"):
        upload(client, name)
    client.put("/api/avatar/choice", json={"name": "b.vrm"})
    (folder / "b.vrm").unlink()
    told = client.get("/api/avatars").json()
    assert told["current"] == "friday.vrm" and told["missing"] is True
    assert client.get("/api/avatar").status_code == 200
    (folder / "friday.vrm").unlink()
    assert client.get("/api/avatars").json()["current"] == "a.vrm"
    (folder / "a.vrm").unlink()
    assert client.get("/api/avatars").json() == {"current": None, "missing": True, "avatars": []}


def test_views_are_kept_apart_and_go_with_their_avatar(client, folder):
    settings = Settings(folder.parent / "settings.json")
    upload(client, "elf.vrm")
    other = {"pos": [1, 1, 1], "target": [0, 1, 0]}
    client.put("/api/avatar/view", json={"name": "friday.vrm", "view": VIEW})
    assert client.put("/api/avatar/view", json={"name": "elf.vrm", "view": other}).status_code == 200
    assert settings.get()["views"] == {"friday.vrm": VIEW, "elf.vrm": other}
    assert client.put("/api/avatar/view", json={"name": "elf.vrm", "view": {"pos": [0, 0, 99], "target": [0, 0, 0]}}).status_code == 400
    client.delete("/api/avatars/elf.vrm")
    assert settings.get()["views"] == {"friday.vrm": VIEW}
    client.put("/api/avatar/view", json={"name": "friday.vrm", "view": None})
    assert settings.get()["views"] == {}


def test_a_link_in_the_folder_is_no_avatar(client, folder, tmp_path):
    outside = tmp_path / "secret.vrm"
    outside.write_bytes(b"secret")
    (folder / "link.vrm").symlink_to(outside)
    assert names(client) == ["friday.vrm"]
    assert client.get("/api/avatars/link.vrm").status_code == 404
    assert client.put("/api/avatar/choice", json={"name": "link.vrm"}).status_code == 404
    assert upload(client, "link.vrm").json()["name"] == "link (2).vrm" and outside.read_bytes() == b"secret"


def test_two_avatars_never_look_like_the_same_file(client, folder):
    """/api/avatar answers for whichever is chosen, so size and time alone won't do."""
    upload(client, "elf.vrm")
    for name in ("elf.vrm", "friday.vrm"):
        os.utime(folder / name, ns=(10**18, 10**18))
    old = client.get("/api/avatar").headers["etag"]
    client.put("/api/avatar/choice", json={"name": "elf.vrm"})
    assert client.get("/api/avatar", headers={"If-None-Match": old}).status_code == 200
