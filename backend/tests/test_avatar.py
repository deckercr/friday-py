from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.avatar import avatar_router

GLB_BYTES = b"glTF\x02\x00\x00\x00rest"


def make_client(path):
    app = FastAPI()
    app.include_router(avatar_router(path))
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
    import os

    path, client = served(tmp_path)
    old = client.get("/api/avatar").headers["etag"]
    path.write_bytes(b"glTF\x02\x00\x00\x00different")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    response = client.get("/api/avatar", headers={"If-None-Match": old})
    assert response.status_code == 200
    assert response.headers["etag"] != old
    assert response.content.endswith(b"different")
